"""Supported native spray choices and the meaning of survivor diagnostics."""

from .contracts import ReitzKHRTCoefficients


def spray_model_issues(models):
    issues = []
    if models.breakup not in {"none", "ReitzKHRT"}:
        issues.append("breakup")
    coefficients = getattr(models, "reitz_khrt", None)
    if (models.breakup == "ReitzKHRT") != (coefficients is not None):
        issues.append("reitz_khrt")
    if models.wall_interaction != "rebound":
        issues.append("wall_interaction")
    if getattr(models, "parcel_energy_transfer", "native_v2312") not in {"native_v2312", "finite_enthalpy_impulse"}:
        issues.append("parcel_energy_transfer")
    if getattr(models, "pending_injection_basis", "volume") not in {"volume", "mass"}:
        issues.append("pending_injection_basis")
    return issues


def breakup_dictionary(models):
    if spray_model_issues(models):
        raise ValueError("HOT_CASE_RECIPE_REQUIRES_EXPLICIT_NO_BREAKUP_AND_REBOUND_OR_CONFIGURED_REITZ_KHRT")
    if models.breakup == "none":
        return "breakupModel none;"
    coefficients = ReitzKHRTCoefficients.model_validate(models.reitz_khrt).model_dump(exclude={"source_evidence"})
    entries = " ".join(f"{name} {value:.16g};" for name, value in coefficients.items())
    return "breakupModel ReitzKHRT;\n    ReitzKHRTCoeffs { defaultCoeffs no; " + entries + " }"


def survivor_history_available(models):
    # KH/RT can change multiplicity and reset child mass0/age. Even survivors
    # with no child ID cannot reconstruct injection history from these fields.
    return models.breakup == "none" and models.wall_interaction == "rebound"


def liquid_age_distribution(parcels, models):
    from .process_analysis import distribution

    if not survivor_history_available(models):
        return {"available": False, "reason": "BREAKUP_OR_WALL_MODEL_DOES_NOT_PRESERVE_INJECTION_AGE"}
    return distribution((p.age_s, p.n_particle * p.mass_one_kg) for p in parcels)
