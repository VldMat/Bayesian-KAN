from kan import *
import sys
import math
import torch.nn.functional as F
from torch.distributions import Normal, kl_divergence



class BayesianSpline(nn.Module):
    """
    Univariate spline psi(z) = sum_k c_k B_k(z) with Bayesian control points.

    prior_family in {"gaussian"}.
    Variational posterior is always mean-field Gaussian (standard SVI choice;
    the prior is what we vary).
    """

    def __init__(self, n_splines, K=8, prior_sigma=1.0):
        super().__init__()
        self.n_splines = n_splines
        self.K = K
        

        centers = torch.linspace(-3.0, 3.0, K)
        self.register_buffer("centers", centers)
        self.register_buffer("width", torch.tensor(6.0 / (K - 1)))

        self.register_buffer("prior_mu",    torch.zeros(n_splines, K))
        self.register_buffer("prior_sigma", torch.full((n_splines, K), prior_sigma))

        self.q_mu  = nn.Parameter(torch.randn(n_splines, K) * 0.1)
        self.q_rho = nn.Parameter(torch.full((n_splines, K), -3.0))

        self._last_c = None

    @property
    def q_sigma(self):
        return F.softplus(self.q_rho) + 1e-6

    def forward(self, z):
        eps = torch.randn_like(self.q_mu)
        c = self.q_mu + self.q_sigma * eps
        

        d = z.unsqueeze(-1) - self.centers
        B = torch.exp(-0.5 * (d / self.width) ** 2)
        return (B * c).sum(dim=-1)


    def kl(self):
        """KL[q || p]. Closed-form for Gaussian-Gaussian, MC otherwise."""
        q = Normal(self.q_mu,self.q_sigma)
        p = Normal(self.prior_mu, self.prior_sigma)
        return kl_divergence(q,p).sum()
    


class DiscreteBayesianSpline(nn.Module):
    """
    UNivariate spline psi(z) = sum_k B_k(z)*c_k with spike-and-slab control poins
    c_k = z_k * w_k, z_k ~ Bernoulli, w_k ~ Gaussian.

    Output is sampled via local reparameterization from the analytical moments E[y(z)],
    Var[y(z)] so it is Gaussian by contruction, safe to feed into downstream Gaussian-prior layers.
    """
    def __init__(self, n_splines, K=2, prior_sigma = 1.0, prior_pi =0.1,
                 basis = "linear_binary"):
        super().__init__()

        if basis == 'linear_binary' and K != 2:
            raise ValueError("linear_binary basis requires K = 2")
        if basis not in {"linear_binary","rbf"}:
            raise ValueError(f"unknow basis: {basis}")
        if not (0.0 < prior_pi < 1.0):
            raise ValueError(f"prior_pi must be in (0, 1), got {prior_pi}")
        

        self.n_splines = n_splines
        self.K = K
        self.basis = basis

        if basis == "rbf":
            centers = torch.linspace(-3.0, 3.0, K)
            self.register_buffer("centers", centers)
            self.register_buffer("width", torch.tensor(6.0 / (K-1)))

        self.register_buffer(
            "prior_sigma",
            torch.full((n_splines, K),float(prior_sigma)),
        )
        logit_pi_value = math.log(prior_pi / (1.0 -prior_pi))
        self.register_buffer(
            "prior_logit_pi",
            torch.full((n_splines, K), logit_pi_value),
        )

        #Slab: w_K ~N(q_mu, softplus(q_rho)**2)
        self.q_mu = nn.Parameter(torch.randn(n_splines,K)*0.01)
        self.q_rho = nn.Parameter(torch.full((n_splines,K), -3.0))

        #Gate:z_k ~ Bernoulli(sigmoid(logit_gamma))
        self.logit_gamma = nn.Parameter(
            torch.full((n_splines, K), logit_pi_value)
        )

    @property
    def q_sigma(self):
        """Slab posterior std. softplus ensures positivity; eps avoids 0"""
        return F.softplus(self.q_rho) + 1e-6
    
    @property
    def gamma(self):
        """Gate posterior probability in [0,1]"""
        return torch.sigmoid(self.logit_gamma)
    
    def _basis(self, z):
        if self.basis == "linear_binary":
            return torch.stack([1.0 - z, z], dim = -1)
        d = z.unsqueeze(-1) - self.centers
        return torch.exp(-0.5 * (d / self.width) ** 2)
    
    def forward(self, z):
        B_basis = self._basis(z)
        gamma = self.gamma
        sigma_q = self.q_sigma

        mu_c = gamma*self.q_mu
        var_c = gamma * sigma_q**2 + gamma * (1 - gamma) * self.q_mu**2
        mean_y = (B_basis * mu_c).sum(dim=-1)
        var_y = (B_basis**2 *var_c).sum(dim=-1).clamp_min(1e-8)
        eps = torch.randn_like(mean_y)
        return mean_y + var_y.sqrt() * eps
    
    def kl(self):
        sigma_q = self.q_sigma
        gamma = self.gamma

        kl_slab = (torch.log(self.prior_sigma / sigma_q)
                   + (sigma_q**2 + self.q_mu**2) / (2.0 * self.prior_sigma**2)
                   - 0.5)
        
        kl_bern = (gamma * (self.logit_gamma - self.prior_logit_pi)
                   -F.softplus(self.logit_gamma)
                   +F.softplus(self.prior_logit_pi))
        return (gamma * kl_slab + kl_bern).sum()
    
class FeatureRouter(nn.Module):
    def __init__(self, x_sample, hidden_dim,
                 K_cont = 8, K_disc = 2,
                 cont_kwargs=None, disc_kwargs=None,
                 atol=1e-6, override_mask=None):
        super().__init__()
        self.hidden_dim = hidden_dim
        if override_mask is not None:
            mask = override_mask.bool()
        else:
            mask= self._detect_discrete(x_sample, atol=atol)
        self.register_buffer("discrete_mask",mask)
        self.register_buffer("disc_idx", mask.nonzero(as_tuple = True)[0])
        self.register_buffer("cont_idx", (~mask).nonzero(as_tuple = True)[0])

        n_cont = int((~mask).sum().item())
        n_disc = int(mask.sum().item())

        if n_cont > 0:
            self.cont_spline = BayesianSpline(
                n_cont * hidden_dim, K = K_cont, **(cont_kwargs or {})
            )
        if n_disc > 0:
            self.disc_spline = DiscreteBayesianSpline(
                n_disc * hidden_dim, K = K_disc, **(disc_kwargs or {})
            )
    
    @staticmethod
    def _detect_discrete(x,atol=1e-6):
        is_zero_or_one = (x.abs() < atol) | ((x -  1).abs() < atol)
        return is_zero_or_one.all(dim=0)
    
    def forward(self, x):
        B = x.shape[0]
        H = self.hidden_dim
        out = x.new_zeros(B, H)

        if hasattr(self, "cont_spline"):
            x_cont = x[:, self.cont_idx]
            z_cont = x_cont.unsqueeze(-1).expand(B, -1, H).reshape(B, -1)
            u_cont = self.cont_spline(z_cont).reshape(B, -1, H)
            out = out + u_cont.sum(dim=1)
        
        if hasattr(self, "disc_spline"):
            x_disc = x[:,self.disc_idx]
            z_disc = x_disc.unsqueeze(-1).expand(B, -1, H).reshape(B, -1)
            u_disc = self.disc_spline(z_disc).reshape(B, -1, H)
            out = out + u_disc.sum(dim=1)
        
        return out
    
    def kl(self):
        total =torch.zeros((), device = self.discrete_mask.device)
        if hasattr(self, "cont_spline"):
            total = total + self.cont_spline.kl()
        if hasattr(self, "disc_spline"):
            total = total + self.disc_spline.kl()
        return total
    
from kan import *
import sys
import math
import torch.nn.functional as F
from torch.distributions import Normal, kl_divergence



class BayesianSpline(nn.Module):
    """
    Univariate spline psi(z) = sum_k c_k B_k(z) with Bayesian control points.

    prior_family in {"gaussian"}.
    Variational posterior is always mean-field Gaussian (standard SVI choice;
    the prior is what we vary).
    """

    def __init__(self, n_splines, K=8, prior_sigma=1.0):
        super().__init__()
        self.n_splines = n_splines
        self.K = K
        

        centers = torch.linspace(-3.0, 3.0, K)
        self.register_buffer("centers", centers)
        self.register_buffer("width", torch.tensor(6.0 / (K - 1)))

        self.register_buffer("prior_mu",    torch.zeros(n_splines, K))
        self.register_buffer("prior_sigma", torch.full((n_splines, K), prior_sigma))

        self.q_mu  = nn.Parameter(torch.randn(n_splines, K) * 0.1)
        self.q_rho = nn.Parameter(torch.full((n_splines, K), -3.0))

        self._last_c = None

    @property
    def q_sigma(self):
        return F.softplus(self.q_rho) + 1e-6

    def forward(self, z):
        eps = torch.randn_like(self.q_mu)
        c = self.q_mu + self.q_sigma * eps
        

        d = z.unsqueeze(-1) - self.centers
        B = torch.exp(-0.5 * (d / self.width) ** 2)
        return (B * c).sum(dim=-1)


    def kl(self):
        """KL[q || p]. Closed-form for Gaussian-Gaussian, MC otherwise."""
        q = Normal(self.q_mu,self.q_sigma)
        p = Normal(self.prior_mu, self.prior_sigma)
        return kl_divergence(q,p).sum()
    


class DiscreteBayesianSpline(nn.Module):
    """
    UNivariate spline psi(z) = sum_k B_k(z)*c_k with spike-and-slab control poins
    c_k = z_k * w_k, z_k ~ Multinomial, w_k ~ Gaussian.

    Output is sampled via local reparameterization from the analytical moments E[y(z)],
    Var[y(z)] so it is Gaussian by contruction, safe to feed into downstream Gaussian-prior layers.
    """
    def __init__(self, n_splines, K=2, prior_sigma = 1.0, prior_pi =0.1,
                 basis = "linear_binary"):
        super().__init__()

        if basis == 'linear_binary' and K != 2:
            raise ValueError("linear_binary basis requires K = 2")
        if basis not in {"linear_binary","rbf"}:
            raise ValueError(f"unknow basis: {basis}")
        if not (0.0 < prior_pi < 1.0):
            raise ValueError(f"prior_pi must be in (0, 1), got {prior_pi}")
        

        self.n_splines = n_splines
        self.K = K
        self.basis = basis

        if basis == "rbf":
            centers = torch.linspace(-3.0, 3.0, K)
            self.register_buffer("centers", centers)
            self.register_buffer("width", torch.tensor(6.0 / (K-1)))

        self.register_buffer(
            "prior_sigma",
            torch.full((n_splines, K),float(prior_sigma)),
        )
        logit_pi_value = math.log(prior_pi / (1.0 -prior_pi))
        self.register_buffer(
            "prior_logit_pi",
            torch.full((n_splines, K), logit_pi_value),
        )

        #Slab: w_K ~N(q_mu, softplus(q_rho)**2)
        self.q_mu = nn.Parameter(torch.randn(n_splines,K)*0.01)
        self.q_rho = nn.Parameter(torch.full((n_splines,K), -3.0))

        #Gate:z_k ~ Bernoulli(sigmoid(logit_gamma))
        self.logit_gamma = nn.Parameter(
            torch.full((n_splines, K), logit_pi_value)
        )

    @property
    def q_sigma(self):
        """Slab posterior std. softplus ensures positivity; eps avoids 0"""
        return F.softplus(self.q_rho) + 1e-6
    
    @property
    def gamma(self):
        """Gate posterior probability in [0,1]"""
        return torch.sigmoid(self.logit_gamma)
    
    def _basis(self, z):
        if self.basis == "linear_binary":
            return torch.stack([1.0 - z, z], dim = -1)
        d = z.unsqueeze(-1) - self.centers
        return torch.exp(-0.5 * (d / self.width) ** 2)
    
    def forward(self, z):
        B_basis = self._basis(z)
        gamma = self.gamma
        sigma_q = self.q_sigma

        mu_c = gamma*self.q_mu
        var_c = gamma * sigma_q**2 + gamma * (1 - gamma) * self.q_mu**2
        mean_y = (B_basis * mu_c).sum(dim=-1)
        var_y = (B_basis**2 *var_c).sum(dim=-1).clamp_min(1e-8)
        eps = torch.randn_like(mean_y)
        return mean_y + var_y.sqrt() * eps
    
    def kl(self):
        sigma_q = self.q_sigma
        gamma = self.gamma

        kl_slab = (torch.log(self.prior_sigma / sigma_q)
                   + (sigma_q**2 + self.q_mu**2) / (2.0 * self.prior_sigma**2)
                   - 0.5)
        
        kl_bern = (gamma * (self.logit_gamma - self.prior_logit_pi)
                   -F.softplus(self.logit_gamma)
                   +F.softplus(self.prior_logit_pi))
        return (gamma * kl_slab + kl_bern).sum()
    
class FeatureRouter(nn.Module):
    def __init__(self, x_sample, hidden_dim,
                 K_cont = 8, K_disc = 2,
                 cont_kwargs=None, disc_kwargs=None,
                 atol=1e-6, override_mask=None):
        super().__init__()
        self.hidden_dim = hidden_dim
        if override_mask is not None:
            mask = override_mask.bool()
        else:
            mask= self._detect_discrete(x_sample, atol=atol)
        self.register_buffer("discrete_mask",mask)
        self.register_buffer("disc_idx", mask.nonzero(as_tuple = True)[0])
        self.register_buffer("cont_idx", (~mask).nonzero(as_tuple = True)[0])

        n_cont = int((~mask).sum().item())
        n_disc = int(mask.sum().item())

        if n_cont > 0:
            self.cont_spline = BayesianSpline(
                n_cont * hidden_dim, K = K_cont, **(cont_kwargs or {})
            )
        if n_disc > 0:
            self.disc_spline = DiscreteBayesianSpline(
                n_disc * hidden_dim, K = K_disc, **(disc_kwargs or {})
            )
    
    @staticmethod
    def _detect_discrete(x,atol=1e-6):
        is_zero_or_one = (x.abs() < atol) | ((x -  1).abs() < atol)
        return is_zero_or_one.all(dim=0)
    
    def forward(self, x):
        B = x.shape[0]
        H = self.hidden_dim
        out = x.new_zeros(B, H)

        if hasattr(self, "cont_spline"):
            x_cont = x[:, self.cont_idx]
            z_cont = x_cont.unsqueeze(-1).expand(B, -1, H).reshape(B, -1)
            u_cont = self.cont_spline(z_cont).reshape(B, -1, H)
            out = out + u_cont.sum(dim=1)
        
        if hasattr(self, "disc_spline"):
            x_disc = x[:,self.disc_idx]
            z_disc = x_disc.unsqueeze(-1).expand(B, -1, H).reshape(B, -1)
            u_disc = self.disc_spline(z_disc).reshape(B, -1, H)
            out = out + u_disc.sum(dim=1)
        
        return out
    
    def kl(self):
        total =torch.zeros((), device = self.discrete_mask.device)
        if hasattr(self, "cont_spline"):
            total = total + self.cont_spline.kl()
        if hasattr(self, "disc_spline"):
            total = total + self.disc_spline.kl()
        return total
    
