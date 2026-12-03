"""Dynamic hardware & RAM headroom guardrails (P01-A spec)."""

import psutil

OS_SAFETY_HEADROOM_MB = 1500.0


def get_resource_status() -> dict:
    """Return live RAM budget and tiered offline admission status."""
    vm = psutil.virtual_memory()
    available_mb = round(vm.available / (1024 * 1024), 1)
    total_mb = round(vm.total / (1024 * 1024), 1)
    usable_budget_mb = round(available_mb - OS_SAFETY_HEADROOM_MB, 1)

    if usable_budget_mb >= 3000:
        tier = "full_offline_allowed"
        offline_stt_allowed = True
        offline_llm_allowed = True
    elif usable_budget_mb >= 1200:
        tier = "single_offline_only"
        offline_stt_allowed = True
        offline_llm_allowed = False
    else:
        tier = "cloud_only"
        offline_stt_allowed = False
        offline_llm_allowed = False

    return {
        "total_ram_mb": total_mb,
        "available_ram_mb": available_mb,
        "os_headroom_mb": OS_SAFETY_HEADROOM_MB,
        "usable_budget_mb": usable_budget_mb,
        "admission_tier": tier,
        "offline_stt_allowed": offline_stt_allowed,
        "offline_llm_allowed": offline_llm_allowed,
        "cpu_percent": psutil.cpu_percent(interval=None),
    }
