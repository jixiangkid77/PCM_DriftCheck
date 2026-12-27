"""Configuration of E18.2: which property of the inputs decides how a width kept from t0 fails, on the arrays of both networks."""

from __future__ import annotations

from dataclasses import dataclass

E17_RUN = "results/E17/20261224_2358"
E172_RUN = "results/E17.2/20261225_1413"                 # input codes of the ResNet-18, chips 8 to 15
E18_RUN = "results/E18/20261228_0318"                    # input codes of the transformer, chips 0 to 7
# arms: (name, network of the stored values, network of the inputs, inputs)
ARMS = (("resnet", "resnet", "resnet", "as they are"), ("resnet_signs", "resnet", "resnet", "random signs"), ("resnet_row_signs", "resnet", "resnet", "one sign per row"),
        ("resnet_on_vit_magnitudes", "resnet", "vit", "magnitudes"),
        ("vit", "vit", "vit", "as they are"), ("vit_magnitudes", "vit", "vit", "magnitudes"), ("vit_positive", "vit", "vit", "positive parts"), ("vit_on_resnet_inputs", "vit", "resnet", "as they are"))
RULES = (("constant", "zero", "constant"), ("probe_t0", "probe", "constant"), ("law_zero", "zero", "law"), ("law", "probe", "law"))


@dataclass(frozen=True)
class E182Config:
    seed_base: int = 20261390            # devices 1; signs 2; reads 3; law 5; replicates 11
    model: str = "hermes1"
    t: tuple = (1.0, 1e2, 1e4, 1e6)
    chips: int = 8
    corr: float = 0.65
    law_draws: int = 16
    share: float = 0.005                 # share of the healthy windows of t0 above each of the two limits
    t_primary: float = 1e4
    n_boot: int = 1000
    level: float = 0.95
    workers: int = 2
