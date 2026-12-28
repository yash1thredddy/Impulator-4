"""
IMP Scoring Module - Multi-criteria scoring for IMP (Invalid Metabolic Panacea) detection.
Decoupled from Streamlit for backend use.

Reference: Dahlin et al., "Assay interference and off-target liabilities of reported histone
acetyltransferase inhibitors" (IMPs 2.0), Nature Communications, 2017.

This module implements the IMP multi-criteria scoring system.

**Components** (weights sum to 100%, no normalization):
1. Efficiency Outlier Score - 45%
2. Distance to Best-in-Class Score - 15%
3. Development Angle Score - 10%
4. Assay Interference Score - 15%
5. PDB Structural Evidence Score - 15%

When PDB is disabled, PDB_Score = 0 and the other four weights are
renormalized by 1/0.85 so scores remain comparable across runs.
Final score includes QED multiplier for drug-likeness: 0.75 + 0.25 * QED

**Efficiency Score Calculation**:
Uses only SEI and BEI (not NSEI/NBEI) to avoid redundancy since normalized
metrics are derived from the same underlying data.

**Interference Score Calculation**:
Converts 5 binary assay interference flags into a 0-1 score: flags_triggered / 5.
Only PAINS, Aggregator, Thiol, Redox, and Fluorescence are counted.
BRENK and NIH remain display-only (not counted in score).
More flags = stronger evidence the compound is a genuine IMP (assay artifact).

**Async Functions** (19.2):
- calculate_imp_score() and calculate_pdb_evidence_score() are async, accepting
  httpx.AsyncClient for PDB queries via asyncio.gather with Semaphore(5).
- PDB dedup via per-PDB-ID detail cache prevents redundant GraphQL queries.
- Pure math scoring functions remain sync (sub-second).
"""

import asyncio
import logging
import math
from collections.abc import Callable

import httpx
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Progress callback type
ProgressCallback = Callable[[float, str], None]

# =============================================================================
# IMP Score Weight Constants (Direct Percentages - Sum to 100%)
# =============================================================================

# Weights follow the IMPs 2.0 manuscript's Experimental Section: distance,
# angle and PDB are taken verbatim from it, interference keeps the value the
# manuscript's prose implies but omits from its list, and efficiency carries the
# remainder so the five sum to 1.00. PDB moved 0.05 -> 0.15 on 2026-12-23; it is
# no longer a tiebreaker but a co-equal line of evidence, per the manuscript's
# own four-evidence-line argument.
WEIGHT_EFFICIENCY = 0.45      # Efficiency Outlier Score
WEIGHT_DISTANCE = 0.15        # Distance to Best-in-Class Score
WEIGHT_ANGLE = 0.10           # Development Angle Score
WEIGHT_INTERFERENCE = 0.15    # Assay Interference Score
WEIGHT_PDB = 0.15             # PDB Structural Evidence Score

# Frozen weights for the deprecated calculate_imp_score_phase1() helper. It
# documents the pre-2026-12-23 split and must keep producing those numbers, so
# it reads these rather than the live constants above; changing a live weight
# would otherwise silently change a "deprecated, unchanged" code path.
LEGACY_PHASE1_WEIGHT_EFFICIENCY = 0.45
LEGACY_PHASE1_WEIGHT_ANGLE = 0.15
LEGACY_PHASE1_WEIGHT_DISTANCE = 0.20

# QED Multiplier constants
QED_MULTIPLIER_FLOOR = 0.75   # Minimum multiplier when QED=0
QED_MULTIPLIER_SCALE = 0.25   # Additional multiplier per QED unit

# Divisor applied to the base score when PDB integration is disabled, so the
# remaining four components are renormalized to 1.00. Without it, the same
# compound scores lower with PDB off than with PDB on, which is a toggle
# artifact rather than evidence, and can move a compound across the 0.90
# Exceptional IMP boundary.
BASE_WEIGHT_WITHOUT_PDB = 1.0 - WEIGHT_PDB

# Interference flag columns COUNTED in score (BRENK and NIH are display-only)
INTERFERENCE_FLAG_COLUMNS = [
    'PAINS_Violation', 'Aggregator_Risk', 'Redox_Reactive',
    'Fluorescence_Interference', 'Thiol_Reactive',
]
INTERFERENCE_FLAG_COUNT = len(INTERFERENCE_FLAG_COLUMNS)  # 5

# Default efficiency metrics (use only SEI and BEI, not NSEI/NBEI)
DEFAULT_EFFICIENCY_METRICS = ['SEI', 'BEI']

# =============================================================================
# PDB Detail Cache (per-PDB-ID, cross-compound dedup) -- D-25, D-27
# =============================================================================

_pdb_details_cache: dict[str, dict] = {}

# GraphQL query fetching ALL fields in one call (D-25, D-28)
_PDB_DETAILS_GRAPHQL = """
query($ids: [String!]!) {
    entries(entry_ids: $ids) {
        rcsb_id
        struct { title }
        rcsb_entry_info { resolution_combined }
        exptl { method }
        rcsb_primary_citation { pdbx_database_id_DOI }
        polymer_entities {
            rcsb_polymer_entity_container_identifiers {
                reference_sequence_identifiers {
                    database_name
                    database_accession
                }
            }
        }
    }
}
"""

GRAPHQL_URL = "https://data.rcsb.org/graphql"


def calculate_efficiency_outlier_score(
    df: pd.DataFrame,
    metrics: list[str] = None
) -> pd.Series:
    """
    Component 1: Efficiency Outlier Score (40% raw weight).

    Quantifies how exceptional the compound's efficiency metrics are compared
    to the cohort using Z-score normalization with sigmoid transformation.

    Uses sigmoid function instead of hard clipping to preserve ranking
    information for exceptional compounds (z > 3).

    Note: Default metrics are SEI and BEI only (not NSEI/NBEI) to avoid
    redundancy since normalized metrics are derived from the same data.

    Args:
        df: DataFrame with efficiency metrics (SEI, BEI, NSEI, NBEI)
        metrics: List of metrics to use (default: ['SEI', 'BEI'])

    Returns:
        pd.Series: Efficiency scores (0-1) for each compound

    Example:
        Given a cohort where SEI mean=8.0, std=2.0 and BEI mean=15.0, std=5.0:
        A compound with SEI=12.0 (z=2.0) and BEI=25.0 (z=2.0):
        sigmoid(2.0) = 0.881 for each metric, average = 0.881
    """
    if metrics is None:
        metrics = DEFAULT_EFFICIENCY_METRICS  # ['SEI', 'BEI']

    missing_metrics = [m for m in metrics if m not in df.columns]
    if missing_metrics:
        raise ValueError(f"Missing efficiency metrics: {missing_metrics}")

    normalized_scores = []

    for metric in metrics:
        std_val = df[metric].std()
        if std_val == 0 or pd.isna(std_val):
            z_score = pd.Series(0.0, index=df.index)
        else:
            z_score = (df[metric] - df[metric].mean()) / std_val

        # Use sigmoid normalization to preserve ranking for exceptional compounds
        # Sigmoid maps z-scores to 0-1 while maintaining ordering
        # z=0 -> 0.5, z=3 -> ~0.95, z=-3 -> ~0.05
        sigmoid_score = 1 / (1 + np.exp(-z_score))

        # Shift and scale so that z=0 maps to 0 and positive z-scores map to (0, 1)
        # This preserves the original behavior for normal compounds while
        # maintaining ranking for outliers (z > 3 still gets progressively higher scores)
        normalized = (sigmoid_score - 0.5) * 2
        normalized = normalized.clip(0, 1)
        normalized_scores.append(normalized)

    efficiency_score = pd.concat(normalized_scores, axis=1).mean(axis=1)
    return efficiency_score


def calculate_angle_score(angles: pd.Series, optimal_angle: float = 45.0) -> pd.Series:
    """
    Component 2: Development Angle Score (10% weight).

    An angle of 45deg represents optimal balance between surface efficiency
    and binding efficiency.

    Args:
        angles: Series of angles (in degrees) from efficiency plane
        optimal_angle: Target angle (default: 45deg)

    Returns:
        pd.Series: Angle scores (0-1) for each compound

    Example:
        A compound at 45 degrees (optimal balanced development):
        >>> # angle_score = 1.0 - abs(45 - 45) / 45 = 1.0
        A compound at 30 degrees (skewed toward one axis):
        >>> # angle_score = 1.0 - abs(30 - 45) / 45 = 0.667
    """
    angle_deviation = (angles - optimal_angle).abs()
    score = 1 - (angle_deviation / optimal_angle)
    return score.clip(0, 1)


def calculate_distance_to_best_score(
    df: pd.DataFrame,
    modulus_column: str = 'Modulus_SEI_BEI'
) -> pd.Series:
    """
    Component 3: Distance to Best-in-Class Score (15% weight).

    Measures how close each compound is to the best-performing compound.

    Args:
        df: DataFrame with modulus values
        modulus_column: Name of modulus column

    Returns:
        pd.Series: Distance scores (0-1) for each compound

    Example:
        Best-in-class compound has modulus=20.0. Query compound modulus=15.0:
        >>> # distance_score = 15.0 / 20.0 = 0.75
    """
    if modulus_column not in df.columns:
        raise ValueError(f"Modulus column '{modulus_column}' not found in DataFrame")

    best_modulus = df[modulus_column].max()

    if np.isnan(best_modulus) or best_modulus <= 0:
        logger.warning("Best modulus is NaN or zero. Returning all zeros.")
        return pd.Series([0.0] * len(df), index=df.index)

    # Normalize by best modulus and clip to ensure 0-1 range
    distance_score = (df[modulus_column] / best_modulus).clip(0, 1)
    return distance_score


def calculate_interference_score(df: pd.DataFrame) -> pd.DataFrame:
    """
    Component 4: Assay Interference Score (15% weight).

    Converts 5 binary assay interference flags into a single 0-1 score.
    Score = number of flags triggered / 5.

    More flags = higher score = stronger evidence of IMP (assay artifact).

    Only these 5 flags are counted (BRENK and NIH are display-only):
        PAINS_Violation, Aggregator_Risk, Redox_Reactive,
        Fluorescence_Interference, Thiol_Reactive

    Args:
        df: DataFrame (may or may not contain interference flag columns)

    Returns:
        DataFrame with added Interference_Score column (0.0-1.0)

    Example:
        Compound triggers PAINS + Aggregator (2 of 5 flags):
        >>> # interference_score = 2 / 5 = 0.4
        Compound triggers all 5 flags:
        >>> # interference_score = 5 / 5 = 1.0
    """
    df = df.copy()

    present_cols = [col for col in INTERFERENCE_FLAG_COLUMNS if col in df.columns]

    if not present_cols:
        logger.warning("No interference flag columns found in DataFrame. Setting Interference_Score = 0.")
        df['Interference_Score'] = 0.0
        return df

    df['Interference_Score'] = df[present_cols].fillna(0).astype(int).sum(axis=1) / INTERFERENCE_FLAG_COUNT
    df['Interference_Score'] = df['Interference_Score'].clip(0.0, 1.0)

    return df


# =============================================================================
# Async PDB dedup helpers (D-25, D-27, D-28)
# =============================================================================


async def _batch_fetch_pdb_details(
    client: httpx.AsyncClient,
    pdb_ids: list[str],
) -> dict[str, dict]:
    """
    Batch-fetch PDB structure details via GraphQL (D-28).

    Fetches resolution, title, method, DOI, and UniProt IDs in a single query
    for all provided PDB IDs.

    Args:
        client: httpx.AsyncClient instance
        pdb_ids: List of PDB IDs to fetch details for

    Returns:
        Dict mapping PDB ID -> detail dict with keys:
        pdb_id, title, resolution, doi, uniprot_ids, url, experimental_method
    """
    if not pdb_ids:
        return {}

    pdb_ids_normalized = [pid.upper() for pid in pdb_ids]

    try:
        response = await client.post(
            GRAPHQL_URL,
            json={"query": _PDB_DETAILS_GRAPHQL, "variables": {"ids": pdb_ids_normalized}},
            timeout=60,
        )

        results: dict[str, dict] = {}

        if response.status_code == 200:
            data = response.json()
            for entry in data.get("data", {}).get("entries", []) or []:
                pid = entry.get("rcsb_id", "")
                if not pid:
                    continue

                # Resolution
                resolution = None
                res_list = (entry.get("rcsb_entry_info") or {}).get("resolution_combined", [])
                if res_list:
                    resolution = float(res_list[0])

                # Title
                title = (entry.get("struct") or {}).get("title")

                # Experimental method
                experimental_method = None
                exptl_list = entry.get("exptl") or []
                if exptl_list:
                    experimental_method = exptl_list[0].get("method")

                # DOI
                doi = (entry.get("rcsb_primary_citation") or {}).get("pdbx_database_id_DOI")

                # UniProt IDs
                uniprot_ids: list[str] = []
                for polymer in entry.get("polymer_entities") or []:
                    container = (polymer or {}).get("rcsb_polymer_entity_container_identifiers") or {}
                    for ref in container.get("reference_sequence_identifiers") or []:
                        if ref.get("database_name") == "UniProt":
                            uid = ref.get("database_accession")
                            if uid and uid not in uniprot_ids:
                                uniprot_ids.append(uid)

                results[pid] = {
                    "pdb_id": pid,
                    "title": title,
                    "resolution": resolution,
                    "doi": doi,
                    "uniprot_ids": uniprot_ids,
                    "url": f"https://www.rcsb.org/structure/{pid}",
                    "experimental_method": experimental_method,
                }

            logger.info(f"PDB GraphQL details fetched: {len(results)}/{len(pdb_ids)}")
        else:
            logger.warning(f"PDB GraphQL details error: status={response.status_code}")

        return results

    except Exception as exc:
        logger.error(f"PDB GraphQL details failed: {exc}")
        return {}


def _assemble_pdb_results(
    pdb_ids: list[str],
    cache: dict[str, dict],
) -> dict:
    """
    Assemble PDB evidence results for a compound from cached PDB details.

    Pure CPU function -- reads from cache, computes score.

    Args:
        pdb_ids: List of PDB IDs for this compound
        cache: The _pdb_details_cache dict

    Returns:
        Dict with pdb_score, num_structures, quality counts, pdb_ids, resolutions
    """
    from backend.modules.pdb_client import (
        classify_resolution_quality,
        compute_pdb_evidence_score,
        is_usable_resolution,
    )

    resolutions: list = []
    quality_classes: list[str] = []

    for pid in pdb_ids:
        detail = cache.get(pid.upper(), {})
        resolution = detail.get("resolution")
        if is_usable_resolution(resolution):
            resolutions.append(resolution)
            quality_class, _ = classify_resolution_quality(resolution)
            quality_classes.append(quality_class)
        else:
            # Same predicate the score uses, so PDB_High_Quality cannot report
            # structures that the score and best-resolution field leave out.
            resolutions.append(None)
            quality_classes.append("N/A")

    num_high = sum(1 for q in quality_classes if q == "***")
    num_medium = sum(1 for q in quality_classes if q == "**")
    num_poor = sum(1 for q in quality_classes if q == "*")

    pdb_score = compute_pdb_evidence_score(resolutions)

    return {
        "pdb_score": pdb_score,
        "num_structures": len(pdb_ids),
        "num_high_quality": num_high,
        "num_medium_quality": num_medium,
        "num_poor_quality": num_poor,
        "pdb_ids": pdb_ids,
        "resolutions": resolutions,
    }


async def _fetch_pdb_for_compound(client: httpx.AsyncClient, smiles: str) -> dict:
    """
    Fetch PDB evidence for a compound, using per-PDB-ID cache for dedup (D-27).

    Flow:
    1. search_similar_ligands(client, smiles) returns PDB IDs
    2. Check _pdb_details_cache for each PDB ID
    3. Batch-fetch uncached PDB IDs via GraphQL (D-28)
    4. Store results in _pdb_details_cache
    5. Assemble combined results from cache

    Args:
        client: httpx.AsyncClient instance
        smiles: SMILES string of compound

    Returns:
        Dict with pdb_score, num_structures, quality counts, pdb_ids, resolutions
    """
    from backend.modules.pdb_client import search_similar_ligands

    # Step 1: Get PDB IDs for this compound's SMILES
    pdb_ids = await search_similar_ligands(client, smiles, similarity_threshold=0.9)
    if not pdb_ids:
        return {
            "pdb_score": 0.0,
            "num_structures": 0,
            "num_high_quality": 0,
            "num_medium_quality": 0,
            "num_poor_quality": 0,
            "pdb_ids": [],
            "resolutions": [],
        }

    # Step 2: Identify uncached PDB IDs
    uncached_ids = [pid for pid in pdb_ids if pid.upper() not in _pdb_details_cache]

    # Step 3: Batch-fetch uncached PDB details via GraphQL (D-28)
    if uncached_ids:
        details = await _batch_fetch_pdb_details(client, uncached_ids)
        for pdb_id, detail in details.items():
            _pdb_details_cache[pdb_id] = detail

        # For any IDs that GraphQL didn't return, cache an empty entry
        for pid in uncached_ids:
            pid_upper = pid.upper()
            if pid_upper not in _pdb_details_cache:
                _pdb_details_cache[pid_upper] = {
                    "pdb_id": pid_upper,
                    "title": None,
                    "resolution": None,
                    "doi": None,
                    "uniprot_ids": [],
                    "url": f"https://www.rcsb.org/structure/{pid_upper}",
                    "experimental_method": None,
                }

    # Step 4: Assemble results from cache for all PDB IDs
    return _assemble_pdb_results(pdb_ids, _pdb_details_cache)


# =============================================================================
# Async scoring functions (D-23, D-24)
# =============================================================================


async def calculate_pdb_evidence_score(
    client: httpx.AsyncClient,
    df: pd.DataFrame,
    use_pdb: bool = False,
    progress_callback: ProgressCallback | None = None
) -> pd.DataFrame:
    """
    Component 5: PDB Structural Evidence Score (15% weight).

    Query RCSB PDB for experimental structures of the compound or close analogs.
    Uses asyncio.gather with Semaphore(5) for concurrent PDB queries (D-24).
    Per-PDB-ID cache provides cross-compound dedup (D-27).

    Args:
        client: httpx.AsyncClient instance for PDB API calls
        df: DataFrame with SMILES column
        use_pdb: If True, query PDB API; if False, return zeros
        progress_callback: Optional callback for progress updates

    Returns:
        DataFrame with added PDB columns

    Example:
        Compound with 20+ resolved structures, all better than 2.0 A, best
        at or below 1.5 A: pdb_score = 1.0
        Compound with no resolved PDB structures: pdb_score = 0.0
    """
    df = df.copy()

    if not use_pdb:
        logger.info("PDB Evidence Score disabled. Returning zeros.")
        df['PDB_Score'] = 0.0
        df['PDB_Num_Structures'] = 0
        df['PDB_High_Quality'] = 0
        df['PDB_Medium_Quality'] = 0
        df['PDB_Poor_Quality'] = 0
        df['PDB_IDs'] = ""
        df['PDB_Best_Resolution'] = np.nan
        return df

    logger.info(f"Querying RCSB PDB for {len(df)} compounds...")

    unique_smiles = df['SMILES'].dropna().unique()

    if progress_callback:
        progress_callback(0.0, f"Querying PDB for {len(unique_smiles)} unique compound(s)...")

    # Async PDB queries using asyncio.gather with Semaphore(5) (D-24)
    sem = asyncio.Semaphore(5)
    completed_count = 0

    async def _bounded_fetch(smiles: str) -> tuple:
        nonlocal completed_count
        async with sem:
            try:
                result = await _fetch_pdb_for_compound(client, smiles)
            except Exception as exc:
                logger.error(f"PDB query failed for {smiles[:50]}: {exc}")
                result = {
                    "pdb_score": 0.0,
                    "num_structures": 0,
                    "num_high_quality": 0,
                    "num_medium_quality": 0,
                    "num_poor_quality": 0,
                    "pdb_ids": [],
                    "resolutions": [],
                }

            completed_count += 1
            if progress_callback:
                progress = completed_count / len(unique_smiles)
                progress_callback(
                    progress,
                    f"Processed {completed_count}/{len(unique_smiles)} compounds "
                    f"({result['num_structures']} structures found)"
                )
            return smiles, result

    tasks = [_bounded_fetch(s) for s in unique_smiles]
    results = await asyncio.gather(*tasks, return_exceptions=True)

    # Process results
    pdb_results: dict[str, dict] = {}
    for item in results:
        if isinstance(item, Exception):
            logger.error(f"PDB gather exception: {item}")
            continue
        smiles, result = item
        pdb_results[smiles] = result

    if progress_callback:
        progress_callback(1.0, "PDB query complete")

    df['PDB_Score'] = df['SMILES'].map(lambda s: pdb_results.get(s, {}).get('pdb_score', 0.0))
    df['PDB_Num_Structures'] = df['SMILES'].map(lambda s: pdb_results.get(s, {}).get('num_structures', 0))
    df['PDB_High_Quality'] = df['SMILES'].map(lambda s: pdb_results.get(s, {}).get('num_high_quality', 0))
    df['PDB_Medium_Quality'] = df['SMILES'].map(lambda s: pdb_results.get(s, {}).get('num_medium_quality', 0))
    df['PDB_Poor_Quality'] = df['SMILES'].map(lambda s: pdb_results.get(s, {}).get('num_poor_quality', 0))

    df['PDB_IDs'] = df['SMILES'].map(
        lambda s: ",".join(pdb_results.get(s, {}).get('pdb_ids', []))
    )

    # Same predicate the score and the quality counts use, so a NaN cannot
    # stand as the best resolution on record.
    from backend.modules.pdb_client import is_usable_resolution

    df['PDB_Best_Resolution'] = df['SMILES'].map(
        lambda s: min(
            [
                r
                for r in pdb_results.get(s, {}).get('resolutions', [])
                if is_usable_resolution(r)
            ],
            default=np.nan,
        )
    )

    total_structures = sum([result['num_structures'] for result in pdb_results.values()])
    logger.info(f"PDB query complete. Found {total_structures} total structures across {len(unique_smiles)} unique compounds.")

    return df


async def calculate_imp_score(
    client: httpx.AsyncClient,
    df: pd.DataFrame,
    use_pdb: bool = True,
    progress_callback: ProgressCallback | None = None
) -> pd.DataFrame:
    """
    Calculate IMP score using all 5 components.

    Weights (sum to 100%, no normalization):
    - Efficiency: 45%
    - Distance: 15%
    - Angle: 10%
    - Interference: 15%
    - PDB: 15%

    QED Multiplier: 0.75 + 0.25 * QED

    When use_pdb=False, PDB_Score = 0 and the remaining four weights are
    renormalized by 1/0.85, so the attainable range stays 0-1 either way.

    Args:
        client: httpx.AsyncClient instance for PDB API calls
        df: DataFrame with efficiency metrics, plane geometry, SMILES, and
            optionally interference flag columns
        use_pdb: If True, query PDB for structural evidence
        progress_callback: Optional callback for PDB progress updates

    Returns:
        pd.DataFrame: Input DataFrame with added IMP score columns

    Example:
        For a compound with:
        - efficiency_score=0.88, distance_score=0.75, angle_score=0.67,
          interference_score=0.4, pdb_score=1.0, QED=0.65

        The PDB term is inverted -- pdb_score=1.0 is ideal structural evidence
        and so contributes nothing to the artifact probability:

        Raw score = (0.88 * 0.45) + (0.75 * 0.15) + (0.67 * 0.10) + (0.4 * 0.15)
                    + ((1 - 1.0) * 0.15)
                  = 0.396 + 0.1125 + 0.067 + 0.06 + 0.0 = 0.6355

        QED multiplier = 0.75 + 0.25 * 0.65 = 0.9125
        Final IMP score = 0.6355 * 0.9125 = 0.580
    """
    df = df.copy()

    required_columns = ['SEI', 'BEI', 'NSEI', 'NBEI', 'Angle_SEI_BEI', 'Modulus_SEI_BEI', 'QED', 'SMILES']
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    # Ensure numeric dtypes -- upstream columns may be object dtype
    numeric_cols = [c for c in required_columns if c != 'SMILES']
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors='coerce')

    # Calculate component scores (sync -- pure math, sub-second)
    df['Efficiency_Score'] = calculate_efficiency_outlier_score(df)
    df['Angle_Score'] = calculate_angle_score(df['Angle_SEI_BEI'])
    df['Distance_Score'] = calculate_distance_to_best_score(df)
    df = calculate_interference_score(df)

    # PDB evidence score (async -- network I/O)
    df = await calculate_pdb_evidence_score(client, df, use_pdb=use_pdb, progress_callback=progress_callback)

    # The IMP score is a FALSE-POSITIVE probability: higher = more likely an
    # artifact. The other four components are suspicion signals, but structural
    # evidence is the opposite -- an experimentally observed target:ligand
    # complex is the strongest available confirmation that a compound binds
    # something real. It therefore enters as (1 - PDB_Score), so strong evidence
    # pulls the score DOWN. Adding PDB_Score directly (the behaviour before
    # 2026-12-28) made crystallographic validation raise the artifact
    # probability, contradicting both the definition of the score and the
    # stated purpose of the component.
    #
    # Absence of structures is NOT evidence of an artifact: most natural
    # products have never been crystallised, and penalising that would make the
    # component a proxy for research attention. A compound with no usable
    # structure therefore has the PDB term omitted entirely and the remaining
    # four weights renormalized, exactly as when use_pdb=False. "Usable" means
    # at least one structure reporting a resolution; entries without one
    # (certain cryo-EM and NMR depositions) are evidence that cannot be
    # assessed, not evidence of absence.
    if use_pdb:
        # PDB_Score.notna() is defence in depth: the mapping above defaults to
        # 0.0, so a NaN should be unreachable, but (1 - NaN) would propagate
        # into IMP_Base_Score and break the [0.0, 1.0] contract. Treating it as
        # absent degrades to the neutral path instead of emitting NaN.
        has_pdb_evidence = (
            (df['PDB_Num_Structures'] > 0)
            & df['PDB_Best_Resolution'].notna()
            & df['PDB_Score'].notna()
        )
    else:
        has_pdb_evidence = pd.Series(False, index=df.index)

    # Per-row: 1.00 where the PDB term applies, 0.85 where it is omitted.
    weight_divisor = np.where(has_pdb_evidence, 1.0, BASE_WEIGHT_WITHOUT_PDB)
    # Clipped at point of use like every other component (see the efficiency,
    # distance and interference scorers). compute_pdb_evidence_score already
    # bounds its output, but IMP_Final_Score itself is never clamped, so it
    # stays inside [0, 1] only while each term honours its own range.
    pdb_term = np.where(
        has_pdb_evidence,
        WEIGHT_PDB * (1.0 - df['PDB_Score'].clip(0.0, 1.0)),
        0.0,
    )

    df['IMP_Base_Score'] = (
        WEIGHT_EFFICIENCY * df['Efficiency_Score'] +
        WEIGHT_DISTANCE * df['Distance_Score'] +
        WEIGHT_ANGLE * df['Angle_Score'] +
        WEIGHT_INTERFERENCE * df['Interference_Score'] +
        pdb_term
    ) / weight_divisor

    # Apply QED multiplier
    df['QED_Multiplier'] = QED_MULTIPLIER_FLOOR + QED_MULTIPLIER_SCALE * df['QED']
    df['IMP_Final_Score'] = df['IMP_Base_Score'] * df['QED_Multiplier']

    # Calculate individual contributions (after QED and renormalization)
    df['Efficiency_Contribution'] = WEIGHT_EFFICIENCY * df['Efficiency_Score'] * df['QED_Multiplier'] / weight_divisor
    df['Angle_Contribution'] = WEIGHT_ANGLE * df['Angle_Score'] * df['QED_Multiplier'] / weight_divisor
    df['Distance_Contribution'] = WEIGHT_DISTANCE * df['Distance_Score'] * df['QED_Multiplier'] / weight_divisor
    df['Interference_Contribution'] = WEIGHT_INTERFERENCE * df['Interference_Score'] * df['QED_Multiplier'] / weight_divisor
    # Note the inversion: this is how much the compound's structural-evidence
    # standing adds to its artifact probability, so it falls to 0.0 for a
    # strongly validated compound and is exactly 0.0 where the term is omitted.
    df['PDB_Contribution'] = pdb_term * df['QED_Multiplier'] / weight_divisor

    df['QED_Impact'] = df['IMP_Final_Score'] - df['IMP_Base_Score']

    return df


def calculate_imp_score_phase1(  # pragma: no cover
    df: pd.DataFrame,
    use_normalized_weights: bool = True
) -> pd.DataFrame:
    """
    Deprecated: Use calculate_imp_score(use_pdb=False) instead.

    Calculate IMP score using Phase 1 components (1-3) only.

    Phase 1 weights, frozen at their pre-2026-12-23 values and independent of
    the live WEIGHT_* constants (raw -> normalized):
    - Efficiency: 45% -> 56.25%
    - Angle: 15% -> 18.75%
    - Distance: 20% -> 25%

    QED Multiplier: 0.75 + 0.25 * QED

    Args:
        df: DataFrame with efficiency metrics and plane geometry
        use_normalized_weights: If True, normalize Phase 1 weights to 100%

    Returns:
        pd.DataFrame: Input DataFrame with added IMP score columns
    """
    df = df.copy()

    required_columns = ['SEI', 'BEI', 'NSEI', 'NBEI', 'Angle_SEI_BEI', 'Modulus_SEI_BEI', 'QED']
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    df['Efficiency_Score'] = calculate_efficiency_outlier_score(df)
    df['Angle_Score'] = calculate_angle_score(df['Angle_SEI_BEI'])
    df['Distance_Score'] = calculate_distance_to_best_score(df)

    if use_normalized_weights:
        total_phase1_weight = (
            LEGACY_PHASE1_WEIGHT_EFFICIENCY
            + LEGACY_PHASE1_WEIGHT_ANGLE
            + LEGACY_PHASE1_WEIGHT_DISTANCE
        )
        w1 = LEGACY_PHASE1_WEIGHT_EFFICIENCY / total_phase1_weight
        w2 = LEGACY_PHASE1_WEIGHT_ANGLE / total_phase1_weight
        w3 = LEGACY_PHASE1_WEIGHT_DISTANCE / total_phase1_weight
    else:
        w1, w2, w3 = (
            LEGACY_PHASE1_WEIGHT_EFFICIENCY,
            LEGACY_PHASE1_WEIGHT_ANGLE,
            LEGACY_PHASE1_WEIGHT_DISTANCE,
        )

    df['IMP_Base_Score'] = (
        w1 * df['Efficiency_Score'] +
        w2 * df['Angle_Score'] +
        w3 * df['Distance_Score']
    )

    df['QED_Multiplier'] = QED_MULTIPLIER_FLOOR + QED_MULTIPLIER_SCALE * df['QED']
    df['IMP_Final_Score'] = df['IMP_Base_Score'] * df['QED_Multiplier']

    return df


def calculate_imp_score_phase2(  # pragma: no cover
    df: pd.DataFrame,
    use_pdb: bool = True,
    progress_callback: ProgressCallback | None = None
) -> pd.DataFrame:
    """
    Deprecated: Use calculate_imp_score() instead.

    Note: This function is deprecated and no longer functional since
    calculate_pdb_evidence_score is now async. Use calculate_imp_score() instead.
    """
    raise NotImplementedError(
        "calculate_imp_score_phase2 is deprecated. Use calculate_imp_score() instead. "
        "PDB evidence scoring is now async."
    )


def create_pdb_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Create compound-level PDB summary from bioactivity dataframe."""
    compound_cols = ['ChEMBL_ID', 'Molecule_Name', 'SMILES']
    pdb_cols = [
        'PDB_Score', 'PDB_Num_Structures',
        'PDB_High_Quality', 'PDB_Medium_Quality', 'PDB_Poor_Quality',
        'PDB_IDs', 'PDB_Best_Resolution'
    ]

    if 'PDB_Score' not in df.columns:
        logger.warning("PDB columns not found in dataframe. Cannot create PDB summary.")
        return pd.DataFrame()

    summary_df = df[compound_cols + pdb_cols].drop_duplicates(subset=['SMILES']).copy()
    summary_df = summary_df.sort_values('PDB_Score', ascending=False).reset_index(drop=True)

    # Safe division - replace inf values from division by zero
    summary_df['PDB_High_Quality_Pct'] = (
        summary_df['PDB_High_Quality'] / summary_df['PDB_Num_Structures'].replace(0, float('nan')) * 100
    ).fillna(0).round(1)

    summary_df['PDB_Medium_Quality_Pct'] = (
        summary_df['PDB_Medium_Quality'] / summary_df['PDB_Num_Structures'].replace(0, float('nan')) * 100
    ).fillna(0).round(1)

    summary_df['PDB_Poor_Quality_Pct'] = (
        summary_df['PDB_Poor_Quality'] / summary_df['PDB_Num_Structures'].replace(0, float('nan')) * 100
    ).fillna(0).round(1)

    logger.info(f"Created PDB summary for {len(summary_df)} unique compounds.")

    return summary_df


# =============================================================================
# IMP Score Breakdown Helper
# =============================================================================

# List of all IMP Score output columns
IMP_SCORE_OUTPUT_COLUMNS = [
    # Raw efficiency metrics (all calculated, displayed)
    'SEI', 'BEI', 'NSEI', 'NBEI',

    # Plane geometry
    'Modulus_SEI_BEI', 'Angle_SEI_BEI',

    # Component scores (0-1)
    'Efficiency_Score', 'Angle_Score', 'Distance_Score', 'Interference_Score', 'PDB_Score',

    # Weighted contributions
    'Efficiency_Contribution', 'Angle_Contribution',
    'Distance_Contribution', 'Interference_Contribution', 'PDB_Contribution',

    # Final calculations
    'IMP_Base_Score', 'QED', 'QED_Multiplier', 'QED_Impact',
    'IMP_Final_Score',

    # PDB details (if available)
    'PDB_Num_Structures', 'PDB_High_Quality', 'PDB_Medium_Quality', 'PDB_Poor_Quality'
]


def _build_component_scores(row: pd.Series) -> dict:
    """Build component scores dict with direct weights (no normalization)."""
    result = {
        'efficiency': {
            'value': row.get('Efficiency_Score'),
            'weight': f'{WEIGHT_EFFICIENCY * 100:.0f}%',
            'contribution': row.get('Efficiency_Contribution'),
            'description': 'Outlier score based on SEI and BEI z-scores'
        },
        'distance': {
            'value': row.get('Distance_Score'),
            'weight': f'{WEIGHT_DISTANCE * 100:.0f}%',
            'contribution': row.get('Distance_Contribution'),
            'description': 'Proximity to best-in-class compound (highest modulus)'
        },
        'angle': {
            'value': row.get('Angle_Score'),
            'weight': f'{WEIGHT_ANGLE * 100:.0f}%',
            'contribution': row.get('Angle_Contribution'),
            'description': 'Proximity to optimal 45 degree development angle'
        },
        'interference': {
            'value': row.get('Interference_Score'),
            'weight': f'{WEIGHT_INTERFERENCE * 100:.0f}%',
            'contribution': row.get('Interference_Contribution'),
            'description': 'Assay interference flags (PAINS, Aggregator, Thiol, Redox, Fluorescence). BRENK/NIH display-only.'
        },
        'pdb': {
            'value': row.get('PDB_Score'),
            'weight': f'{WEIGHT_PDB * 100:.0f}%',
            'contribution': row.get('PDB_Contribution'),
            'description': 'Structural validation from RCSB PDB'
        },
    }
    return result


def get_imp_score_breakdown(row: pd.Series) -> dict:
    """
    Get a complete breakdown of IMP score components for a single compound.

    Returns dict with all individual scores and their interpretations,
    organized by category for easy frontend display.

    Args:
        row: A pandas Series containing IMP score columns

    Returns:
        dict with sections: efficiency_metrics, plane_geometry, component_scores,
                          final_calculation, pdb_details
    """
    return {
        'efficiency_metrics': {
            'SEI': {
                'value': row.get('SEI'),
                'description': 'Surface Efficiency Index (pActivity / PSA*100)',
                'used_in_score': True
            },
            'BEI': {
                'value': row.get('BEI'),
                'description': 'Binding Efficiency Index (pActivity / MW*1000)',
                'used_in_score': True
            },
            'NSEI': {
                'value': row.get('NSEI'),
                'description': 'Normalized SEI (pActivity / NPOL) - display only',
                'used_in_score': False
            },
            'NBEI': {
                'value': row.get('NBEI'),
                'description': 'Normalized BEI (pActivity / NHA) - display only',
                'used_in_score': False
            },
        },
        'plane_geometry': {
            'modulus': {
                'value': row.get('Modulus_SEI_BEI'),
                'description': (
                    'The modulus measures the distance of the combined efficiency vector '
                    '(SEI, BEI) from the origin on the efficiency plane. It represents the '
                    'overall efficiency magnitude of a compound. While derived from SEI and BEI, '
                    'the modulus is independent of the development angle--the angle only defines '
                    "the vector's direction, not its magnitude."
                )
            },
            'angle': {
                'value': row.get('Angle_SEI_BEI'),
                'optimal': 45.0,
                'description': 'Development trajectory angle. 45 degrees is optimal (balanced). <30 = too hydrophobic, >60 = too polar.'
            },
        },
        'component_scores': _build_component_scores(row),
        'final_calculation': {
            'base_score': row.get('IMP_Base_Score'),
            'qed': row.get('QED'),
            'qed_multiplier': row.get('QED_Multiplier'),
            'qed_formula': '0.75 + 0.25 * QED',
            'qed_impact': row.get('QED_Impact'),
            'final_score': row.get('IMP_Final_Score'),
        },
        'pdb_details': {
            'num_structures': row.get('PDB_Num_Structures', 0),
            'high_quality': row.get('PDB_High_Quality', 0),
            'medium_quality': row.get('PDB_Medium_Quality', 0),
            'poor_quality': row.get('PDB_Poor_Quality', 0),
            'pdb_ids': row.get('PDB_IDs', ''),
            'best_resolution': row.get('PDB_Best_Resolution'),
        }
    }


def create_detailed_pdb_summary(df: pd.DataFrame, progress_callback: ProgressCallback | None = None) -> pd.DataFrame:
    """
    Create detailed PDB summary with Title, Resolution, Quality, Experimental Method, UniProt IDs.

    This function is pure CPU -- reads from _pdb_details_cache and DataFrame columns
    populated by calculate_pdb_evidence_score (D-26). Zero network calls.

    Args:
        df: DataFrame with PDB_IDs column (comma-separated PDB IDs per compound)
        progress_callback: Optional callback for progress updates

    Returns:
        DataFrame with columns: PDB_ID, ChEMBL_ID, Molecule_Name, Title, Resolution,
                               Quality, Experimental_Method, UniProt_IDs
    """
    if 'PDB_IDs' not in df.columns:
        logger.warning("PDB_IDs column not found in dataframe. Cannot create detailed PDB summary.")
        return pd.DataFrame()

    from backend.modules.pdb_client import classify_resolution_quality

    # Collect all unique PDB IDs with their associated compounds (vectorized)
    valid_mask = df['PDB_IDs'].notna() & (df['PDB_IDs'].astype(str).str.strip() != '')
    valid = df.loc[valid_mask, ['PDB_IDs', 'ChEMBL_ID', 'Molecule_Name']].copy()

    if valid.empty:
        logger.info("No PDB IDs found in data.")
        return pd.DataFrame()

    # Explode comma-separated PDB_IDs into individual rows
    valid['_pdb_list'] = valid['PDB_IDs'].astype(str).str.split(',')
    exploded = valid.explode('_pdb_list')
    exploded['_pdb_id'] = exploded['_pdb_list'].str.strip().str.upper()
    exploded = exploded[exploded['_pdb_id'] != ''].copy()

    # Group by PDB_ID to collect associated compounds
    pdb_compound_map: dict[str, list[tuple[str, str]]] = {}
    for pdb_id, group in exploded.groupby('_pdb_id'):
        chembl_ids = group['ChEMBL_ID'].fillna('').tolist()
        mol_names = group['Molecule_Name'].apply(
            lambda x: x if pd.notna(x) else ''
        ).tolist()
        pdb_compound_map[pdb_id] = list(zip(chembl_ids, mol_names))

    unique_pdb_ids = list(pdb_compound_map.keys())

    logger.info(f"Building detailed summary for {len(unique_pdb_ids)} unique PDB structures...")

    if progress_callback:
        progress_callback(0.0, f"Processing details for {len(unique_pdb_ids)} PDB structures...")

    detailed_data = []

    for i, pdb_id in enumerate(unique_pdb_ids):
        # Read from _pdb_details_cache (populated by calculate_pdb_evidence_score)
        pdb_info = _pdb_details_cache.get(pdb_id, {})

        # Get resolution and quality
        resolution = pdb_info.get('resolution')
        if resolution is not None:
            quality, _ = classify_resolution_quality(resolution)
            resolution_str = f"{resolution:.2f}"
        else:
            quality = 'N/A'
            resolution_str = 'N/A'

        # Get associated compounds
        compounds = pdb_compound_map.get(pdb_id, [])
        chembl_ids = list(set([c[0] for c in compounds if c[0]]))
        mol_names = list(set([c[1] for c in compounds if c[1]]))

        # Get UniProt IDs from cache
        api_uniprots = pdb_info.get('uniprot_ids', [])

        detailed_data.append({
            'PDB_ID': pdb_id,
            'ChEMBL_ID': ', '.join(chembl_ids) if chembl_ids else 'N/A',
            'Molecule_Name': ', '.join(mol_names) if mol_names else 'N/A',
            'Title': pdb_info.get('title') or 'N/A',
            'Resolution': resolution_str,
            'Quality': quality,
            'Experimental_Method': pdb_info.get('experimental_method') or 'N/A',
            'UniProt_IDs': ', '.join(api_uniprots) if api_uniprots else 'N/A'
        })

        if progress_callback and i % 10 == 0:
            progress = (i + 1) / len(unique_pdb_ids)
            progress_callback(progress, f"Processed {i + 1}/{len(unique_pdb_ids)} PDB structures")

    if progress_callback:
        progress_callback(1.0, "PDB detail fetch complete")

    # Create DataFrame and sort by quality then resolution
    pdb_df = pd.DataFrame(detailed_data)

    if not pdb_df.empty:
        # Sort by quality (*** first) then by resolution (lowest first)
        quality_order = {'***': 1, '**': 2, '*': 3, 'N/A': 4}
        pdb_df['Quality_Sort'] = pdb_df['Quality'].map(lambda x: quality_order.get(x, 4))
        pdb_df['Resolution_Sort'] = pdb_df['Resolution'].apply(
            lambda x: float(x) if x != 'N/A' else 999.0
        )
        pdb_df = pdb_df.sort_values(['Quality_Sort', 'Resolution_Sort']).drop(
            columns=['Quality_Sort', 'Resolution_Sort']
        ).reset_index(drop=True)

    logger.info(f"Created detailed PDB summary for {len(pdb_df)} structures.")

    return pdb_df
