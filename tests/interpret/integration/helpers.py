import arviz as az


def summarize_draws(draws, prob, dims=("chain", "draw")):
    """Mean and HDI bounds of `draws`, computed over `dims`."""
    hdi = az.hdi(draws, prob=prob, dim=list(dims))
    return [
        draws.mean(dims).item(),
        hdi.sel(ci_bound="lower").item(),
        hdi.sel(ci_bound="upper").item(),
    ]
