"""Services for DDNavigator frontend."""
from frontend.services.backend_client import (
    DDNavigatorAPIClient,
    get_api_client,
    set_session_id,
    JobResponse,
    CompoundListResponse,
)
from frontend.services.azure_storage import (
    is_azure_configured,
    list_results,
    list_local_results,
    download_result,
    load_result_dataframe,
    load_result_json,
    get_result_files,
    get_cached_result,
    get_cache_stats,
    delete_from_cache,
    clear_cache as clear_azure_cache,
    # Smart loaders that use storage_path first
    smart_download_result,
    smart_load_summary,
    smart_load_dataframe,
)

__all__ = [
    # Backend client
    "DDNavigatorAPIClient",
    "get_api_client",
    "get_compounds_cached",
    "set_session_id",
    "JobResponse",
    "CompoundListResponse",
    # Azure storage (direct read with local cache)
    "is_azure_configured",
    "list_results",
    "list_local_results",
    "download_result",
    "load_result_dataframe",
    "load_result_json",
    "get_result_files",
    "get_cached_result",
    "get_cache_stats",
    "delete_from_cache",
    "clear_azure_cache",
    # Smart loaders that use storage_path first
    "smart_download_result",
    "smart_load_summary",
    "smart_load_dataframe",
]


def get_compounds_cached(*args, **kwargs):
    """Lazy Streamlit-backed cached compound listing wrapper."""
    from frontend.services.streamlit_cache import get_compounds_cached as _cached

    return _cached(*args, **kwargs)


def _clear_compounds_cached():
    from frontend.services.streamlit_cache import get_compounds_cached as _cached

    return _cached.clear()


get_compounds_cached.clear = _clear_compounds_cached
