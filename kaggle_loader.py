
"""
KAGGLE DATASET LOADER
=====================

Authentication:
    1. Local Windows/Jupyter: JSON .env credentials
    2. Google Colab: Colab Secrets / environment variables

Features:
    1. Load Kaggle datasets
    2. Load Kaggle competitions
    3. Search datasets by keyword
    4. Search competitions by keyword
    5. List available files
    6. Load a specific CSV
    7. Load all CSV files
    8. Cache downloaded files locally
    9. Reuse cache after Jupyter kernel restart
    10. Inspect and clear cache
    11. List all cached datasets
    12. Google Drive cache support in Colab

Usage:
    import kaggle_loader as kl

    df = kl.load_kaggle_csv("owner/dataset-name", "train.csv")

    data = kl.load_kaggle_csv("owner/dataset-name")

    train = kl.load_kaggle_competition("titanic", "train.csv")

    cached_datasets = kl.list_cached_kaggle_datasets()
"""

import os
import json
import shutil
import zipfile
import warnings
import sys
from typing import Any
from pathlib import Path

import pandas as pd

# pylint: disable=too-many-lines

# ============================================================
# 1. CONFIGURATION
# ============================================================

# JSON credentials file beside this Python module.
# Example:
# {
#     "username": "your_username",
#     "key": "your_api_key"
# }

ENV_PATH = Path(__file__).resolve().parent / ".env"

# Environment variables take priority over the local JSON file.
# This supports Google Colab Secrets.

KAGGLE_USERNAME = os.getenv("KAGGLE_USERNAME")
KAGGLE_KEY = os.getenv("KAGGLE_KEY")

# Cache location.
#
# Windows default:
# C:\Users\username\.kaggle_loader_cache
#
# Colab:
# Configure KAGGLE_CACHE_DIR before importing this module.
#
# Example:
# /content/drive/MyDrive/KaggleCache

CACHE_DIR = Path(
    os.getenv(
        "KAGGLE_CACHE_DIR",
        str(Path.home() / ".kaggle_loader_cache")
    )
).expanduser()

CACHE_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================
# 2. AUTHENTICATION
# ============================================================

def _initialize_kaggle():
    """
    Initialize Kaggle API authentication.

    Priority:
        1. KAGGLE_USERNAME and KAGGLE_KEY environment variables.
        2. Local JSON .env file.

    Environment variables are useful for Google Colab.
    JSON .env is useful for Windows and Jupyter.
    """

    username = os.getenv("KAGGLE_USERNAME")
    key = os.getenv("KAGGLE_KEY")

    # Fallback to local JSON credentials.
    if (not username or not key) and ENV_PATH.exists():

        try:
            with open(ENV_PATH, "r", encoding="utf-8") as file:
                credentials = json.load(file)

        except json.JSONDecodeError as error:
            raise ValueError(
                "Your .env file must contain valid JSON."
            ) from error

        username = username or credentials.get("username")
        key = key or credentials.get("key")

    if not username or not key:

        raise ValueError(
            "Kaggle credentials not found.\n\n"
            "For Windows/Jupyter:\n"
            "Create a JSON .env file beside kaggle_loader.py "
            "with username and key.\n\n"
            "For Google Colab:\n"
            "Set KAGGLE_USERNAME and KAGGLE_KEY from Colab Secrets "
            "before importing kaggle_loader."
        )

    # Set credentials before importing Kaggle.
    os.environ["KAGGLE_USERNAME"] = username
    os.environ["KAGGLE_KEY"] = key

    try:

        from kaggle.api.kaggle_api_extended import KaggleApi

        kaggle_api = KaggleApi()
        kaggle_api.authenticate()

        print("Kaggle authentication successful!")

        return kaggle_api

    except Exception as error:

        raise RuntimeError(
            "Kaggle authentication failed.\n"
            "Check your username, API key and Kaggle package.\n"
            f"Error: {error}"
        ) from error

api = _initialize_kaggle()

# ============================================================
# 3. HELPER FUNCTIONS
# ============================================================

def _safe_name(value):
    """Convert an identifier into a safe cache folder name."""

    return "".join(
        character
        if character.isalnum() or character in "-_"
        else "_"
        for character in str(value)
    )

def _get_cache_folder(source, identifier):
    """Get or create a cache folder for a dataset or competition."""

    folder = (
        CACHE_DIR
        / source
        / _safe_name(identifier)
    )

    folder.mkdir(parents=True, exist_ok=True)

    return folder

def _get_file_name(file_object):
    """Extract filename from a Kaggle SDK file object."""

    if isinstance(file_object, str):
        return file_object

    for attribute in ("name", "ref"):

        value = getattr(file_object, attribute, None)

        if value:
            return str(value)

    return None

def _get_file_objects(file_result: Any) -> list[Any]:
    """Handle different Kaggle SDK file-list response formats."""

    if isinstance(file_result, (list, tuple)):
        return list(file_result)

    files = getattr(file_result, "files", None)

    if files is None:
        return []

    return list(files)

def _get_search_items(response: Any, attribute: str) -> list[Any]:
    """Handle different Kaggle SDK search response formats."""

    if isinstance(response, (list, tuple)):
        return list(response)

    items = getattr(response, attribute, None)

    if items is None:
        return []

    return list(items)

def _get_csv_names(file_objects):
    """Return filenames ending in .csv."""

    names = []

    for file_object in file_objects:

        name = _get_file_name(file_object)

        if name and name.lower().endswith(".csv"):
            names.append(name)

    return names

def _find_local_file(folder, filename):
    """Find a downloaded file inside its cache folder."""

    relative_path = Path(filename)

    # Prevent path traversal.
    if relative_path.is_absolute() or ".." in relative_path.parts:
        return None

    root = Path(folder).resolve()
    direct_path = (root / relative_path).resolve()

    if root not in direct_path.parents and direct_path != root:
        return None

    if direct_path.is_file():
        return direct_path

    matches = list(
        root.rglob(Path(filename).name)
    )

    if matches:
        return matches[0]

    return None

def _read_csv(path, **kwargs):
    """Read CSV with UTF-8 and Latin-1 fallback."""

    try:
        return pd.read_csv(path, **kwargs)

    except UnicodeDecodeError:
        if "encoding" in kwargs:
            raise

        return pd.read_csv(
            path,
            encoding="latin-1",
            **kwargs
        )

def _extract_zip_files(folder):
    """
    Extract ZIP files inside the cache folder.

    Includes protection against ZIP path traversal.
    """

    folder = Path(folder).resolve()

    for zip_path in folder.rglob("*.zip"):

        try:

            with zipfile.ZipFile(zip_path, "r") as archive:

                for member in archive.infolist():

                    destination = (
                        folder / member.filename
                    ).resolve()

                    if (
                        destination != folder
                        and folder not in destination.parents
                    ):

                        warnings.warn(
                            f"Skipping unsafe ZIP member: {member.filename}"
                        )

                        continue

                    archive.extract(member, folder)

        except zipfile.BadZipFile:

            warnings.warn(
                f"Invalid ZIP file: {zip_path}"
            )

def _display_dataframe(dataframe):
    """Display DataFrame in Jupyter or print it otherwise."""

    try:

        from IPython.display import display

        display(dataframe)

    except ImportError:

        print(dataframe)

def _get_download_count(item):
    """Safely retrieve dataset download count."""

    return getattr(item, "downloadCount", 0) or 0

# ============================================================
# 4. SEARCH KAGGLE DATASETS
# ============================================================

def search_kaggle_datasets(keyword, limit=None):
    """
    Search Kaggle datasets by keyword.

    Results are sorted by download count:
        Highest downloads -> Lowest downloads

    Parameters:
        keyword: Search keyword.
        limit: Maximum number of results.
               None retrieves all available search pages.

    Example:
        search_kaggle_datasets("boston", limit=20)
    """

    if not keyword or not keyword.strip():
        raise ValueError("Enter a search keyword.")

    if limit is not None and limit <= 0:
        return pd.DataFrame()

    print(f"Searching Kaggle datasets: {keyword}")

    all_results = []
    seen = set()
    page = 1

    while True:

        results = api.dataset_list(
            search=keyword.strip(),
            page=page
        )

        results = _get_search_items(results, "datasets")

        if not results:
            break

        for item in results:

            reference = getattr(item, "ref", None)

            if reference and reference not in seen:

                seen.add(reference)

                all_results.append({

                    "ref": reference,

                    "title": getattr(
                        item, "title", None
                    ),

                    "size": getattr(
                        item, "size", None
                    ),

                    "last_updated": getattr(
                        item, "lastUpdated", None
                    ),

                    "download_count": _get_download_count(item),

                    "usability": getattr(
                        item, "usabilityRating", None
                    )

                })

        # Kaggle API search pagination.
        if len(results) < 20:
            break

        page += 1

    dataframe = pd.DataFrame(all_results)

    if not dataframe.empty:

        dataframe["download_count"] = pd.to_numeric(
            dataframe["download_count"],
            errors="coerce"
        ).fillna(0)

        dataframe = dataframe.sort_values(
            by="download_count",
            ascending=False,
            kind="stable"
        ).reset_index(drop=True)

        # Apply limit after sorting.
        if limit is not None:
            dataframe = dataframe.head(limit)

        dataframe.index = dataframe.index + 1
        dataframe.index.name = "rank"

    print(f"\nTotal matching datasets: {len(dataframe)}")
    print("Sorted by highest download count.")

    if not dataframe.empty:
        _display_dataframe(dataframe)

    return dataframe

# ============================================================
# 5. SEARCH KAGGLE COMPETITIONS
# ============================================================

def search_kaggle_competitions(keyword, limit=20):
    """
    Search Kaggle competitions.

    Example:
        search_kaggle_competitions("titanic")
    """

    if not keyword or not keyword.strip():
        raise ValueError("Enter a search keyword.")

    if limit is not None and limit <= 0:
        return pd.DataFrame()

    results = api.competitions_list(
        search=keyword.strip(),
        page=1
    )

    items = _get_search_items(
        results,
        "competitions"
    )

    if limit is not None:
        items = items[:limit]

    rows = []

    for item in items:

        rows.append({

            "ref": getattr(item, "ref", None),

            "title": getattr(item, "title", None),

            "category": getattr(item, "category", None),

            "reward": getattr(item, "reward", None),

            "team_count": getattr(item, "teamCount", None),

            "deadline": getattr(item, "deadline", None)

        })

    result = pd.DataFrame(rows)

    print(f"\nCompetition search: {keyword}")
    print(f"Results: {len(result)}")

    if not result.empty:
        _display_dataframe(result)

    return result

# ============================================================
# 6. LIST KAGGLE FILES
# ============================================================

def list_kaggle_files(identifier, source="datasets"):
    """
    List files available in a dataset or competition.

    Examples:
        list_kaggle_files("owner/dataset-name")

        list_kaggle_files(
            "titanic",
            source="competitions"
        )
    """

    source = source.lower()

    if source in ("dataset", "datasets"):

        source = "datasets"

        result = api.dataset_list_files(identifier)

    elif source in ("competition", "competitions"):

        source = "competitions"

        result = api.competition_list_files(identifier)

    else:

        raise ValueError(
            "source must be datasets or competitions."
        )

    file_objects = _get_file_objects(result)

    rows = []

    for item in file_objects:

        rows.append({

            "filename": _get_file_name(item),

            "size_bytes": getattr(
                item, "totalBytes", None
            ),

            "creation_date": getattr(
                item, "creationDate", None
            )

        })

    dataframe = pd.DataFrame(rows)

    print(f"\nFiles available in {identifier}:")

    if not dataframe.empty:
        _display_dataframe(dataframe)

    return dataframe

# ============================================================
# 7. DOWNLOAD ONE FILE
# ============================================================

def _download_one_file(
    identifier,
    filename,
    source,
    version=None
):
    """
    Download one file using the authenticated Kaggle SDK.

    Checks the local cache before downloading.

    Note:
        The standard Kaggle file-download method does not
        reliably support selecting historical dataset versions.
    """

    folder = _get_cache_folder(
        source,
        identifier
    )

    # Check cache first.
    cached_file = _find_local_file(
        folder,
        filename
    )

    if cached_file:

        print(f"Cache hit: {cached_file}")

        return cached_file

    print(f"Downloading {filename} from Kaggle...")

    if source == "datasets":

        if version is not None:

            warnings.warn(
                "Historical dataset version selection is not "
                "implemented by this file-download method. "
                "The latest available file may be downloaded."
            )

        api.dataset_download_file(
            dataset=identifier,
            file_name=filename,
            path=str(folder),
            force=False,
            quiet=True
        )

    elif source == "competitions":

        api.competition_download_file(
            competition=identifier,
            file_name=filename,
            path=str(folder),
            force=False,
            quiet=True
        )

    else:

        raise ValueError("Invalid source.")

    # Extract downloaded ZIP archives.
    _extract_zip_files(folder)

    downloaded_file = _find_local_file(
        folder,
        filename
    )

    if downloaded_file:

        print(f"Downloaded successfully: {downloaded_file}")

        return downloaded_file

    # Fallback for an archive containing one CSV.
    csv_files = list(folder.rglob("*.csv"))

    if len(csv_files) == 1:

        return csv_files[0]

    raise FileNotFoundError(
        f"Could not locate downloaded file: {filename}\n"
        f"Cache folder: {folder}"
    )

# ============================================================
# 8. LOAD ONE CSV
# ============================================================

def _load_one_csv(
    identifier,
    filename,
    source,
    version=None,
    **read_csv_kwargs
):
    """Download and load one CSV file."""

    path = _download_one_file(
        identifier=identifier,
        filename=filename,
        source=source,
        version=version
    )

    dataframe = _read_csv(
        path,
        **read_csv_kwargs
    )

    print("\nCSV loaded successfully!")
    print(f"File: {filename}")
    print(f"Rows: {dataframe.shape[0]}")
    print(f"Columns: {dataframe.shape[1]}")
    print(f"Shape: {dataframe.shape}")

    return dataframe

# ============================================================
# 9. LOAD ALL CSV FILES
# ============================================================

def load_all_kaggle_csvs(
    identifier,
    source="datasets",
    version=None,
    **read_csv_kwargs
):
    """
    Load every CSV file from a Kaggle dataset or competition.

    Returns:
        Dictionary containing DataFrames.

    Example:
        data = load_all_kaggle_csvs(
            "owner/dataset-name"
        )

        train = data["train.csv"]
    """

    source = source.lower()

    if source in ("dataset", "datasets"):

        source = "datasets"

        result = api.dataset_list_files(identifier)

    elif source in ("competition", "competitions"):

        source = "competitions"

        result = api.competition_list_files(identifier)

    else:

        raise ValueError(
            "source must be datasets or competitions."
        )

    file_objects = _get_file_objects(result)

    csv_names = _get_csv_names(file_objects)

    if not csv_names:

        print("No CSV files found.")

        return {}

    print(f"\nFound {len(csv_names)} CSV files.")

    dataframes = {}

    for filename in csv_names:

        try:

            dataframe = _load_one_csv(
                identifier=identifier,
                filename=filename,
                source=source,
                version=version,
                **read_csv_kwargs
            )

            dataframes[filename] = dataframe

        except Exception as error:

            warnings.warn(
                f"Failed to load {filename}: {error}"
            )

    print("\nCSV loading completed.")

    return dataframes

# ============================================================
# 10. LOAD KAGGLE DATASET
# ============================================================

def load_kaggle_csv(
    dataset,
    filename=None,
    version=None,
    search_limit=10,
    **read_csv_kwargs
):
    """
    Load a Kaggle dataset.

    Examples:

        # Load a particular CSV.
        df = load_kaggle_csv(
            "owner/dataset-name",
            "train.csv"
        )

        # Load every CSV.
        data = load_kaggle_csv(
            "owner/dataset-name"
        )

        # Search if identifier is invalid.
        results = load_kaggle_csv("house prices")

    Additional pandas arguments are supported:

        df = load_kaggle_csv(
            "owner/dataset-name",
            "train.csv",
            encoding="utf-8"
        )
    """

    if not dataset:

        raise ValueError(
            "Provide a Kaggle dataset identifier or keyword."
        )

    try:

        result = api.dataset_list_files(dataset)

        file_objects = _get_file_objects(result)

        available_names = [
            _get_file_name(item)
            for item in file_objects
        ]

        available_names = [
            name for name in available_names if name
        ]

    except Exception as error:

        print(f"Could not access dataset: {dataset}")
        print(f"Searching Kaggle instead: {dataset}")

        try:

            return search_kaggle_datasets(
                dataset,
                limit=search_limit
            )

        except Exception as search_error:

            raise RuntimeError(
                f"Dataset lookup failed: {error}\n"
                f"Search failed: {search_error}"
            ) from search_error

    if not available_names:

        print("No files found in this dataset.")

        return {}

    # Load one specific file.
    if filename:

        matched = next(
            (
                name for name in available_names
                if name.lower() == filename.lower()
            ),
            None
        )

        if matched:

            return _load_one_csv(
                identifier=dataset,
                filename=matched,
                source="datasets",
                version=version,
                **read_csv_kwargs
            )

        print(f"\nFile '{filename}' was not found.")
        print("Available CSV files will be loaded instead.")

    # Load all CSV files.
    return load_all_kaggle_csvs(
        identifier=dataset,
        source="datasets",
        version=version,
        **read_csv_kwargs
    )

# ============================================================
# 11. LOAD KAGGLE COMPETITION
# ============================================================

def load_kaggle_competition(
    competition,
    filename=None,
    search_limit=10,
    **read_csv_kwargs
):
    """
    Load a Kaggle competition.

    Examples:

        # Load train.csv.
        train = load_kaggle_competition(
            "titanic",
            "train.csv"
        )

        # Load every CSV.
        data = load_kaggle_competition("titanic")

        # Search competitions by keyword.
        results = load_kaggle_competition("house prices")
    """

    if not competition:

        raise ValueError(
            "Provide a competition identifier or keyword."
        )

    try:

        result = api.competition_list_files(competition)

        file_objects = _get_file_objects(result)

        available_names = [
            _get_file_name(item)
            for item in file_objects
        ]

        available_names = [
            name for name in available_names if name
        ]

    except Exception as error:

        print(
            f"Could not access competition: {competition}"
        )

        print(
            f"Searching Kaggle: {competition}"
        )

        try:

            return search_kaggle_competitions(
                competition,
                limit=search_limit
            )

        except Exception as search_error:

            raise RuntimeError(
                f"Competition lookup failed: {error}\n"
                f"Search failed: {search_error}"
            ) from search_error

    if not available_names:

        print("No files found in this competition.")

        return {}

    # Load one specific CSV.
    if filename:

        matched = next(
            (
                name for name in available_names
                if name.lower() == filename.lower()
            ),
            None
        )

        if matched:

            return _load_one_csv(
                identifier=competition,
                filename=matched,
                source="competitions",
                **read_csv_kwargs
            )

        print(f"\nFile '{filename}' was not found.")
        print("Loading available CSV files instead.")

    # Load all CSV files.
    return load_all_kaggle_csvs(
        identifier=competition,
        source="competitions",
        **read_csv_kwargs
    )

# ============================================================
# 12. CACHE LOCATION
# ============================================================

def get_kaggle_cache_location():
    """Print and return the local Kaggle cache directory."""

    print(f"Kaggle cache location:\n{CACHE_DIR}")

    return CACHE_DIR

# ============================================================
# 13. SHOW CACHE
# ============================================================

def show_kaggle_cache():
    """Display cached files and their sizes."""

    if not CACHE_DIR.exists():

        print("Cache directory does not exist.")

        return pd.DataFrame()

    rows = []

    for path in CACHE_DIR.rglob("*"):

        if path.is_file():

            rows.append({

                "file": str(
                    path.relative_to(CACHE_DIR)
                ),

                "size_MB": round(
                    path.stat().st_size / (1024 * 1024),
                    3
                ),

                "modified": pd.to_datetime(
                    path.stat().st_mtime,
                    unit="s"
                )

            })

    dataframe = pd.DataFrame(rows)

    if dataframe.empty:

        print("Cache is empty.")

    else:

        print(f"Cached files: {len(dataframe)}")

        _display_dataframe(dataframe)

    return dataframe

def list_cached_kaggle_datasets():
    """
    Return one row for each dataset stored in the local cache.

    Returns:
        dataset
        files
        size_MB
        modified
        cache_path
    """

    dataset_root = CACHE_DIR / "datasets"

    columns = [
        "dataset",
        "files",
        "size_MB",
        "modified",
        "cache_path"
    ]

    if not dataset_root.exists():

        print("No cached Kaggle datasets found.")

        return pd.DataFrame(columns=columns)

    rows = []

    for dataset_folder in sorted(dataset_root.iterdir()):

        if not dataset_folder.is_dir():
            continue

        files = [
            path
            for path in dataset_folder.rglob("*")
            if path.is_file()
        ]

        if not files:
            continue

        rows.append({

            "dataset": dataset_folder.name,

            "files": len(files),

            "size_MB": round(
                sum(
                    path.stat().st_size
                    for path in files
                ) / (1024 * 1024),
                3
            ),

            "modified": pd.to_datetime(
                max(
                    path.stat().st_mtime
                    for path in files
                ),
                unit="s"
            ),

            "cache_path": str(dataset_folder)

        })

    dataframe = pd.DataFrame(
        rows,
        columns=columns
    )

    if dataframe.empty:

        print("No cached Kaggle datasets found.")

    else:

        print(f"Cached datasets: {len(dataframe)}")

        _display_dataframe(dataframe)

    return dataframe

# ============================================================
# 14. CLEAR CACHE
# ============================================================

def clear_kaggle_cache(
    source=None,
    identifier=None
):
    """
    Clear cached files manually.

    Nothing is automatically deleted.

    Examples:

        # Clear entire cache.
        clear_kaggle_cache()

        # Clear all datasets.
        clear_kaggle_cache(source="datasets")

        # Clear one dataset.
        clear_kaggle_cache(
            source="datasets",
            identifier="owner/dataset-name"
        )

        # Clear all competitions.
        clear_kaggle_cache(source="competitions")
    """

    if source is None:

        if identifier is not None:

            raise ValueError(
                "Specify source when clearing one identifier."
            )

        if CACHE_DIR.exists():

            shutil.rmtree(CACHE_DIR)

        CACHE_DIR.mkdir(
            parents=True,
            exist_ok=True
        )

        print("Entire Kaggle cache cleared.")

        return

    source = source.lower()

    if source in ("dataset", "datasets"):

        source = "datasets"

    elif source in ("competition", "competitions"):

        source = "competitions"

    else:

        raise ValueError(
            "source must be datasets or competitions."
        )

    target = CACHE_DIR / source

    if identifier:

        target = target / _safe_name(identifier)

    if target.exists():

        shutil.rmtree(target)

        print(f"Cache cleared: {target}")

    else:

        print("No matching cache found.")

# ============================================================
# 15. MODULE INFORMATION
# ============================================================

def kaggle_loader_info():
    """Display Python, Kaggle, credentials and cache information."""

    import importlib.metadata

    try:

        version = importlib.metadata.version("kaggle")

    except Exception:

        version = "Unknown"

    print("\n" + "=" * 55)
    print("KAGGLE LOADER INFORMATION")
    print("=" * 55)

    print(f"Python: {sys.executable}")
    print(f"Kaggle package: {version}")

    print(f"Credentials file: {ENV_PATH}")
    print(f"Credentials file exists: {ENV_PATH.exists()}")

    print(
        "Authentication source: "
        + (
            "Environment variables"
            if KAGGLE_USERNAME and KAGGLE_KEY
            else "Local JSON .env"
        )
    )

    print(f"Cache directory: {CACHE_DIR}")
    print("Authentication: Initialized")

    print("=" * 55)

# ============================================================
# 16. INITIALIZATION MESSAGE
# ============================================================

print("\n" + "=" * 55)
print("KAGGLE LOADER READY")
print("=" * 55)

print("Authentication: Successful")
print(f"Cache: {CACHE_DIR}")
print("Functions: Available")

print("=" * 55)