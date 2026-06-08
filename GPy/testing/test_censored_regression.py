import numpy as np

import GPy


def test_censored_gaussian_uses_additive_missing_noise():
    likelihood = GPy.likelihoods.CensoredGaussian(variance=0.25, sigma_missing=0.4)

    tau_i = 2.0
    v_i = 0.6
    y_i = 0.1

    _, mu_hat, sigma2_hat = likelihood.moments_match_ep(y_i, tau_i, v_i, censoring_i=1)

    m_cav = v_i / tau_i
    s2_cav = 1.0 / tau_i
    total_variance = 0.25 + 0.4 ** 2
    s2_tot = total_variance + s2_cav
    z = (m_cav - y_i) / np.sqrt(s2_tot)
    phi_div_phi = GPy.util.univariate_Gaussian.derivLogCdfNormal(z)

    expected_mu_hat = m_cav + phi_div_phi / np.sqrt(total_variance * tau_i ** 2 + tau_i)
    expected_sigma2_hat = (
        s2_cav
        - (phi_div_phi / (total_variance * tau_i ** 2 + tau_i)) * (z + phi_div_phi)
    )

    assert np.allclose(mu_hat, expected_mu_hat)
    assert np.allclose(sigma2_hat, expected_sigma2_hat)


def test_censored_gaussian_supports_below_censoring_direction():
    likelihood = GPy.likelihoods.CensoredGaussian(variance=0.25, sigma_missing=0.4)

    tau_i = 2.0
    v_i = 0.6
    y_i = 0.1

    _, mu_hat, sigma2_hat = likelihood.moments_match_ep(y_i, tau_i, v_i, censoring_i=-1)

    m_cav = v_i / tau_i
    s2_cav = 1.0 / tau_i
    total_variance = 0.25 + 0.4 ** 2
    s2_tot = total_variance + s2_cav
    z = (y_i - m_cav) / np.sqrt(s2_tot)
    phi_div_phi = GPy.util.univariate_Gaussian.derivLogCdfNormal(z)

    expected_mu_hat = m_cav - phi_div_phi / np.sqrt(total_variance * tau_i ** 2 + tau_i)
    expected_sigma2_hat = (
        s2_cav
        - (phi_div_phi / (total_variance * tau_i ** 2 + tau_i)) * (z + phi_div_phi)
    )

    assert np.allclose(mu_hat, expected_mu_hat)
    assert np.allclose(sigma2_hat, expected_sigma2_hat)


def test_gp_censored_regression_exposes_sigma_missing_parameter():
    X = np.linspace(0.0, 1.0, 6)[:, None]
    Y = np.sin(X)
    censoring = np.zeros_like(Y)
    censoring[::2] = 1

    model = GPy.models.GPCensoredRegression(X, Y, censoring, sigma_missing=0.3)

    assert hasattr(model.likelihood, "sigma_missing")
    assert np.allclose(float(model.likelihood.sigma_missing), 0.3)
    assert "CensoredGaussian.sigma_missing" in model.parameter_names()
