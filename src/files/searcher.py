"""
File searcher utility for recursively scanning directories.

This module provides functionality to retrieve file metadata from directories
with optional filtering capabilities.
"""

from pathlib import Path
from typing import Callable, List, Optional, Union


def search_files(
    directory_path: Union[str, Path],
    *,
    extension_filter: Optional[Union[str, List[str]]] = None,
    subfolder_filter: Optional[Union[str, List[str]]] = None,
    filename_filter: Optional[Union[str, Callable[[str], bool]]] = None,
) -> List[dict]:
    """
    Retrieve all files under a directory, including subfolders.

    Args:
        directory_path: Path to the directory to search
        extension_filter: Filter by file extension(s). Can be:
            - Single string (e.g., ".py")
            - List of strings (e.g., [".py", ".txt"])
            - If None, no filtering by extension
        subfolder_filter: Filter files that are in specific subfolder(s).
            Checks if any of the specified strings appear in the file's path.
            Can be:
            - Single string (e.g., "tests")
            - List of strings (e.g., ["tests", "src"])
            - If None, no filtering by subfolder
        filename_filter: Filter by filename. Can be:
            - String (checks if it appears in the filename)
            - Callable that takes filename and returns bool
            - If None, no filtering by filename

    Returns:
        List of dictionaries with the following properties:
        - absolute_filepath: str - Absolute path to the file
        - file_name: str - Name of the file (without path)
        - file_extension: str - File extension including dot (e.g., ".py")
        - parent_folder: str - Parent folder name (not full path)

    Example:
        >>> files = search_files("/path/to/project", extension_filter=[".py", ".txt"])
        >>> files = search_files("/path/to/project", subfolder_filter="tests")
        >>> files = search_files("/path/to/project", filename_filter=lambda n: "test" in n)
    """
    directory = Path(directory_path).resolve()

    if not directory.exists():
        raise ValueError(f"Directory does not exist: {directory_path}")

    if not directory.is_dir():
        raise ValueError(f"Path is not a directory: {directory_path}")

    # Normalize filters
    extensions = _normalize_extension_filter(extension_filter)
    subfolders = _normalize_list_filter(subfolder_filter)

    files = []

    for file_path in directory.rglob("*"):
        if not file_path.is_file():
            continue

        # Apply extension filter
        if extensions and file_path.suffix.lower() not in extensions:
            continue

        # Apply subfolder filter
        if subfolders:
            file_path_str = str(file_path)
            if not any(subfolder in file_path_str for subfolder in subfolders):
                continue

        # Apply filename filter
        if filename_filter is not None:
            if isinstance(filename_filter, str):
                if filename_filter not in file_path.name:
                    continue
            elif callable(filename_filter):
                if not filename_filter(file_path.name):
                    continue

        # Extract metadata
        files.append(
            {
                "absolute_filepath": str(file_path.absolute()),
                "file_name": file_path.name,
                "file_extension": file_path.suffix
                or "",  # Empty string if no extension
                "parent_folder": file_path.parent.name,
            }
        )

    return files


def _normalize_extension_filter(
    filter_value: Optional[Union[str, List[str]]],
) -> Optional[List[str]]:
    """
    Normalize extension filter values to a list format with leading dots.

    Args:
        filter_value: String, list of strings, or None

    Returns:
        List of normalized extension strings (with leading dots) or None
    """
    if filter_value is None:
        return None

    if isinstance(filter_value, str):
        ext = filter_value.lower()
        return [f".{ext}" if not ext.startswith(".") else ext]

    normalized = []
    for ext in filter_value:
        ext = ext.lower()
        normalized.append(f".{ext}" if not ext.startswith(".") else ext)
    return normalized


def _normalize_list_filter(
    filter_value: Optional[Union[str, List[str]]],
) -> Optional[List[str]]:
    """
    Normalize filter values to a list format.

    Args:
        filter_value: String, list of strings, or None

    Returns:
        List of normalized strings or None
    """
    if filter_value is None:
        return None

    if isinstance(filter_value, str):
        return [filter_value.lower()]

    return [f.lower() for f in filter_value]
