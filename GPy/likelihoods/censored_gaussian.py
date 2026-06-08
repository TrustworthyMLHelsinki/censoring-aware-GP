# Copyright (c) 2012-2014 The GPy authors (see AUTHORS.txt)
# Licensed under the BSD 3-clause license (see LICENSE.txt)

import numpy as np
from scipy import stats
from ..util.univariate_Gaussian import std_norm_pdf, std_norm_cdf, derivLogCdfNormal, logCdfNormal
from . import link_functions
from .likelihood import Likelihood
from ..core.parameterization import Param
from paramz.transformations import Logexp

class CensoredGaussian(Likelihood):
    """
    Censored Gaussian likelihood

    .. See also::
        likelihood.py, for the parent class
    """
    def __init__(self, gp_link=None, variance=1., censoring=None, name='CensoredGaussian',
             censored_is_below=True, sigma_missing=0.):

        self.censored_is_below = censored_is_below

        if gp_link is None:
            gp_link = link_functions.Identity()

        if not isinstance(gp_link, link_functions.Identity):
            print("Warning, Exact inference is not implemeted for non-identity link functions,\
            if you are not already, ensure Laplace inference_method is used")

        super(CensoredGaussian, self).__init__(gp_link, name=name)

        self.variance = Param('variance', variance, Logexp())
        self.sigma_missing = Param('sigma_missing', sigma_missing, Logexp())
        self.link_parameters(self.variance, self.sigma_missing)

        if isinstance(gp_link, link_functions.Identity):
            self.log_concave = True

    def to_dict(self):
        """
        Convert the object into a json serializable dictionary.

        Note: It uses the private method _save_to_input_dict of the parent.

        :return dict: json serializable dictionary containing the needed information to instantiate the object
        """

        input_dict = super(CensoredGaussian, self)._save_to_input_dict()
        input_dict["class"] = "GPy.likelihoods.CensoredGaussian"
        input_dict["variance"] = self.variance.values.tolist()
        input_dict["sigma_missing"] = self.sigma_missing.values.tolist()
        return input_dict

    def _preprocess_values(self, Y, censoring):
        Y_prep = Y.copy()
        c = censoring.flatten()
        assert np.all(np.isin(c, [-1, 0, 1])), "censoring must be in {-1,0,1}."
        return Y_prep
    

    def moments_match_ep(self, Y_i, tau_i, v_i, censoring_i, Y_metadata_i=None):
        """
        censoring_i meaning:
          0  -> observed exactly (Gaussian)
         -1  -> censored below  (event y <= Y_i; Y_i is threshold c)
         +1  -> censored above  (event y >= Y_i; Y_i is threshold c)

        A legacy binary {0, 1} censoring array should be converted before model
        construction: use -1 for below-censoring or +1 for above-censoring.
        """
        # Cavity mean and variance
        m_cav = v_i / tau_i
        s2_cav = 1.0 / tau_i

        cens_code = int(np.sign(censoring_i))  # should be -1, 0, or +1

        if cens_code == 0:
            # Standard Gaussian observation: y observed exactly
            variance = float(self.variance)
            s2_tot = variance + s2_cav
            Z_hat = (1/np.sqrt(2*np.pi*s2_tot)) * np.exp(-0.5*((Y_i - m_cav)**2)/s2_tot)

            # Posterior moments of f under Gaussian * cavity Gaussian
            mu_hat = m_cav + (s2_cav/s2_tot) * (Y_i - m_cav)
            sigma2_hat = s2_cav - (s2_cav**2)/s2_tot
            return Z_hat, mu_hat, sigma2_hat

        elif cens_code in (-1, +1):
            # Censored event: either y <= c (below) or y >= c (above)
            # Use unified z so that:
            #   above:  Z = P(y >= c) = Phi((m_cav - c)/sqrt(s2_tot))
            #   below:  Z = P(y <= c) = Phi((c - m_cav)/sqrt(s2_tot))
            variance = float(self.variance) + float(self.sigma_missing) ** 2
            s2_tot = variance + s2_cav
            side = float(cens_code)  # +1 above, -1 below
            z = side * (m_cav - Y_i) / np.sqrt(s2_tot)

            phi_div_Phi = derivLogCdfNormal(z)  # phi(z)/Phi(z)
            log_Z_hat = logCdfNormal(z)         # log Phi(z)

            # EP matched moments for tilted ~ N(f|m_cav,s2_cav) * Phi(z(f))
            denom = np.sqrt(variance * tau_i**2 + tau_i)  # equals tau_i*sqrt(s2_tot)
            mu_hat = m_cav + side * phi_div_Phi / denom
            sigma2_hat = 1.0/tau_i - (phi_div_Phi/(variance*tau_i**2 + tau_i)) * (z + phi_div_Phi)

            return np.exp(log_Z_hat), mu_hat, sigma2_hat

        else:
            raise ValueError("censoring_i must be in {-1,0,+1}.")


    def variational_expectations(self, Y, m, v, gh_points=None, Y_metadata=None):
        if isinstance(self.gp_link, link_functions.Probit):

            if gh_points is None:
                gh_x, gh_w = self._gh_points()
            else:
                gh_x, gh_w = gh_points


            gh_w = gh_w / np.sqrt(np.pi)
            shape = m.shape
            m,v,Y = m.flatten(), v.flatten(), Y.flatten()
            Ysign = np.where(Y==1,1,-1)
            X = gh_x[None,:]*np.sqrt(2.*v[:,None]) + (m*Ysign)[:,None]
            p = std_norm_cdf(X)
            p = np.clip(p, 1e-9, 1.-1e-9) # for numerical stability
            N = std_norm_pdf(X)
            F = np.log(p).dot(gh_w)
            NoverP = N/p
            dF_dm = (NoverP*Ysign[:,None]).dot(gh_w)
            dF_dv = -0.5*(NoverP**2 + NoverP*X).dot(gh_w)
            return F.reshape(*shape), dF_dm.reshape(*shape), dF_dv.reshape(*shape), None
        else:
            raise NotImplementedError

    def _predictive_observation_variance(self, Y_metadata=None):
        return float(self.variance) + float(self.sigma_missing) ** 2

    def predictive_values(self, mu, var, full_cov=False, Y_metadata=None):
        obs_variance = self._predictive_observation_variance(Y_metadata=Y_metadata)
        if full_cov:
            if var.ndim == 2:
                var += np.eye(var.shape[0]) * obs_variance
            if var.ndim == 3:
                var += np.atleast_3d(np.eye(var.shape[0]) * obs_variance)
        else:
            var += obs_variance
        return mu, var


    def predictive_mean(self, mu, variance, Y_metadata=None):
        return mu

    def predictive_variance(self, mu, variance, pred_mean, Y_metadata=None):
        return self._predictive_observation_variance(Y_metadata=Y_metadata) + variance

    def pdf_link(self, inv_link_f, y, Y_metadata=None):
        """
        Likelihood function given inverse link of f.

        .. math::
            p(y_{i}|\\lambda(f_{i})) = \\lambda(f_{i})^{y_{i}}(1-f_{i})^{1-y_{i}}

        :param inv_link_f: latent variables inverse link of f.
        :type inv_link_f: Nx1 array
        :param y: data
        :type y: Nx1 array
        :param Y_metadata: Y_metadata not used in bernoulli
        :returns: likelihood evaluated for this point
        :rtype: float

        .. Note:
            Each y_i must be in {0, 1}
        """
        #objective = (inv_link_f**y) * ((1.-inv_link_f)**(1.-y))
        return np.where(y==1, inv_link_f, 1.-inv_link_f)

    def logpdf_link(self, inv_link_f, y, Y_metadata=None):
        """
        Log Likelihood function given inverse link of f.

        .. math::
            \\ln p(y_{i}|\\lambda(f_{i})) = y_{i}\\log\\lambda(f_{i}) + (1-y_{i})\\log (1-f_{i})

        :param inv_link_f: latent variables inverse link of f.
        :type inv_link_f: Nx1 array
        :param y: data
        :type y: Nx1 array
        :param Y_metadata: Y_metadata not used in bernoulli
        :returns: log likelihood evaluated at points inverse link of f.
        :rtype: float
        """
        #objective = y*np.log(inv_link_f) + (1.-y)*np.log(inv_link_f)
        p = np.where(y==1, inv_link_f, 1.-inv_link_f)
        return np.log(np.clip(p, 1e-9 ,np.inf))

    def dlogpdf_dlink(self, inv_link_f, y, Y_metadata=None):
        """
        Gradient of the pdf at y, given inverse link of f w.r.t inverse link of f.

        .. math::
            \\frac{d\\ln p(y_{i}|\\lambda(f_{i}))}{d\\lambda(f)} = \\frac{y_{i}}{\\lambda(f_{i})} - \\frac{(1 - y_{i})}{(1 - \\lambda(f_{i}))}

        :param inv_link_f: latent variables inverse link of f.
        :type inv_link_f: Nx1 array
        :param y: data
        :type y: Nx1 array
        :param Y_metadata: Y_metadata not used in bernoulli
        :returns: gradient of log likelihood evaluated at points inverse link of f.
        :rtype: Nx1 array
        """
        #grad = (y/inv_link_f) - (1.-y)/(1-inv_link_f)
        #grad = np.where(y, 1./inv_link_f, -1./(1-inv_link_f))
        ff = np.clip(inv_link_f, 1e-9, 1-1e-9)
        denom = np.where(y==1, ff, -(1-ff))
        return 1./denom

    def d2logpdf_dlink2(self, inv_link_f, y, Y_metadata=None):
        """
        Hessian at y, given inv_link_f, w.r.t inv_link_f the hessian will be 0 unless i == j
        i.e. second derivative logpdf at y given inverse link of f_i and inverse link of f_j  w.r.t inverse link of f_i and inverse link of f_j.


        .. math::
            \\frac{d^{2}\\ln p(y_{i}|\\lambda(f_{i}))}{d\\lambda(f)^{2}} = \\frac{-y_{i}}{\\lambda(f)^{2}} - \\frac{(1-y_{i})}{(1-\\lambda(f))^{2}}

        :param inv_link_f: latent variables inverse link of f.
        :type inv_link_f: Nx1 array
        :param y: data
        :type y: Nx1 array
        :param Y_metadata: Y_metadata not used in bernoulli
        :returns: Diagonal of log hessian matrix (second derivative of log likelihood evaluated at points inverse link of f.
        :rtype: Nx1 array

        .. Note::
            Will return diagonal of hessian, since every where else it is 0, as the likelihood factorizes over cases
            (the distribution for y_i depends only on inverse link of f_i not on inverse link of f_(j!=i)
        """
        #d2logpdf_dlink2 = -y/(inv_link_f**2) - (1-y)/((1-inv_link_f)**2)
        #d2logpdf_dlink2 = np.where(y, -1./np.square(inv_link_f), -1./np.square(1.-inv_link_f))
        arg = np.where(y==1, inv_link_f, 1.-inv_link_f)
        ret =  -1./np.square(np.clip(arg, 1e-9, 1e9))
        if np.any(np.isinf(ret)):
            stop
        return ret

    def d3logpdf_dlink3(self, inv_link_f, y, Y_metadata=None):
        """
        Third order derivative log-likelihood function at y given inverse link of f w.r.t inverse link of f

        .. math::
            \\frac{d^{3} \\ln p(y_{i}|\\lambda(f_{i}))}{d^{3}\\lambda(f)} = \\frac{2y_{i}}{\\lambda(f)^{3}} - \\frac{2(1-y_{i}}{(1-\\lambda(f))^{3}}

        :param inv_link_f: latent variables passed through inverse link of f.
        :type inv_link_f: Nx1 array
        :param y: data
        :type y: Nx1 array
        :param Y_metadata: Y_metadata not used in bernoulli
        :returns: third derivative of log likelihood evaluated at points inverse_link(f)
        :rtype: Nx1 array
        """
        assert np.atleast_1d(inv_link_f).shape == np.atleast_1d(y).shape
        #d3logpdf_dlink3 = 2*(y/(inv_link_f**3) - (1-y)/((1-inv_link_f)**3))
        state = np.seterr(divide='ignore')
        # TODO check y \in {0, 1} or {-1, 1}
        d3logpdf_dlink3 = np.where(y==1, 2./(inv_link_f**3), -2./((1.-inv_link_f)**3))
        np.seterr(**state)
        return d3logpdf_dlink3

    def predictive_quantiles(self, mu, var, quantiles, Y_metadata=None):
        obs_variance = self._predictive_observation_variance(Y_metadata=Y_metadata)
        return [stats.norm.ppf(q/100.) * np.sqrt(var + obs_variance) + mu for q in quantiles]

    def samples(self, gp, Y_metadata=None, samples=1):
        """
        Returns a set of samples of observations based on a given value of the latent variable.

        :param gp: latent variable
        :param samples: number of samples to draw for each latent location
        """
        obs_variance = self._predictive_observation_variance(Y_metadata=Y_metadata)
        orig_shape = gp.shape
        gp = gp.flatten()
        Ysim = np.array([
            np.random.normal(
                self.gp_link.transf(gpj),
                scale=np.sqrt(obs_variance),
                size=samples,
            )
            for gpj in gp
        ])
        if samples == 1:
            return Ysim.reshape(orig_shape)
        return Ysim

    def exact_inference_gradients(self, dL_dKdiag,Y_metadata=None):
        return np.zeros(self.size)

    def update_gradients(self, gradients):
        gradients = np.atleast_1d(gradients)
        if gradients.size > 0:
            self.variance.gradient = gradients[0]
        if gradients.size > 1:
            self.sigma_missing.gradient = gradients[1]

    def dlogpdf_link_dtheta(self, f, y, Y_metadata=None):
        dlogpdf_dtheta = np.zeros((self.size, f.shape[0], f.shape[1]))
        dlogpdf_dtheta[0,:,:] = self.dlogpdf_link_dvar(f, y, Y_metadata=Y_metadata)
        if self.size > 1:
            dlogpdf_dtheta[1,:,:] = self.dlogpdf_link_dsigma_missing(f, y, Y_metadata=Y_metadata)
        return dlogpdf_dtheta

    def dlogpdf_link_dvar(self, link_f, y, Y_metadata=None):
        """
        Gradient of the log-likelihood function at y given link(f), w.r.t variance parameter (noise_variance)

        .. math::
            \\frac{d \\ln p(y_{i}|\\lambda(f_{i}))}{d\\sigma^{2}} = -\\frac{N}{2\\sigma^{2}} + \\frac{(y_{i} - \\lambda(f_{i}))^{2}}{2\\sigma^{4}}

        :param link_f: latent variables link(f)
        :type link_f: Nx1 array
        :param y: data
        :type y: Nx1 array
        :param Y_metadata: Y_metadata not used in gaussian
        :returns: derivative of log likelihood evaluated at points link(f) w.r.t variance parameter
        :rtype: float
        """
        e = y - link_f
        s_4 = 1.0/(self.variance**2)
        dlik_dsigma = -0.5/self.variance + 0.5*s_4*np.square(e)
        return dlik_dsigma

    def dlogpdf_link_dsigma_missing(self, link_f, y, Y_metadata=None):
        if Y_metadata is None or 'censored' not in Y_metadata:
            return np.zeros_like(link_f)

        censoring = np.asarray(Y_metadata['censored'])
        censored = np.not_equal(censoring, 0)
        total_variance = self.variance + self.sigma_missing**2
        e = y - link_f
        dlogpdf_dtotal_variance = -0.5/total_variance + 0.5*np.square(e)/(total_variance**2)
        return 2.0 * self.sigma_missing * dlogpdf_dtotal_variance * censored
