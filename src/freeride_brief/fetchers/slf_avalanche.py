"""SLF Avalanche Bulletin fetcher using GeoJSON + Shapely point-in-polygon."""

from typing import Any, Optional
import httpx

from freeride_brief.fetchers._http import get_with_retry
from shapely.geometry import Point, shape

from freeride_brief.models import SLFAvalancheBulletin, SLFProblemDetail

SLF_BULLETIN_URL = "https://aws.slf.ch/api/bulletin/caaml/en/geojson"

DANGER_RATING_MAP = {
    "low": 1,
    "moderate": 2,
    "considerable": 3,
    "high": 4,
    "very_high": 5,
}


def _extract_max_danger(ratings: list[dict[str, Any]]) -> tuple[Optional[int], Optional[str], Optional[str]]:
    if not ratings:
        return None, None, None
    best_num = 0
    best_sub = None
    best_elev = None
    for r in ratings:
        val_str = str(r.get("mainValue", "")).lower()
        num = DANGER_RATING_MAP.get(val_str, 0)
        if num >= best_num:
            best_num = num
            custom = r.get("customData", {}) or {}
            ch_data = custom.get("CH", {}) or {}
            best_sub = ch_data.get("subdivision")
            elev = r.get("elevation", {}) or {}
            lb = elev.get("lowerBound")
            ub = elev.get("upperBound")
            if lb and ub:
                best_elev = f"{lb}–{ub}m"
            elif lb:
                best_elev = f">{lb}m"
            elif ub:
                best_elev = f"<{ub}m"
    return (best_num if best_num > 0 else None), best_sub, best_elev


def fetch_slf_bulletin(
    lat: float = 46.7945,
    lon: float = 8.3930,
    timeout_s: float = 25.0,
    client: Optional[httpx.Client] = None,
) -> tuple[Optional[SLFAvalancheBulletin], list[str]]:
    """Fetch active SLF bulletin and match Engelberg region via Shapely polygon."""
    warnings: list[str] = []
    own_client = client is None
    if own_client:
        client = httpx.Client(timeout=timeout_s, follow_redirects=True)

    try:
        resp = get_with_retry(client, SLF_BULLETIN_URL)
        resp.raise_for_status()
        geojson = resp.json()
        features = geojson.get("features", [])
        target_pt = Point(lon, lat)

        matched_props = None
        for feat in features:
            geom = feat.get("geometry")
            if not geom:
                continue
            poly = shape(geom)
            if poly.contains(target_pt):
                matched_props = feat.get("properties", {})
                break

        if matched_props is None:
            warnings.append("SLF bulletin: no warning region polygon contains Engelberg")
            return None, warnings

        regions = matched_props.get("regions", [])
        region_id = regions[0].get("regionID") if regions else None
        region_name = regions[0].get("name") if regions else None

        danger_num, subdivision, elev_bound = _extract_max_danger(
            matched_props.get("dangerRatings", [])
        )

        problems_raw = matched_props.get("avalancheProblems", []) or []
        problems: list[str] = []
        problem_details: list[SLFProblemDetail] = []
        aspects_set: set[str] = set()
        for p in problems_raw:
            ptype = p.get("problemType")
            if ptype and ptype not in problems:
                problems.append(ptype)
            p_aspects = list(p.get("aspects", []) or [])
            for asp in p_aspects:
                aspects_set.add(asp)

            p_elev = p.get("elevation", {}) or {}
            lb, ub = p_elev.get("lowerBound"), p_elev.get("upperBound")
            if lb and ub:
                p_elev_bound = f"{lb}–{ub}m"
            elif lb:
                p_elev_bound = f">{lb}m"
            elif ub:
                p_elev_bound = f"<{ub}m"
            else:
                p_elev_bound = None

            p_rating = DANGER_RATING_MAP.get(str(p.get("dangerRatingValue", "")).lower())
            p_sub = ((p.get("customData") or {}).get("CH") or {}).get("subdivision")
            if ptype:
                problem_details.append(
                    SLFProblemDetail(
                        problem_type=ptype,
                        danger_rating=p_rating,
                        subdivision=p_sub,
                        elevation_bound=p_elev_bound,
                        aspects=p_aspects,
                        comment=p.get("comment"),
                    )
                )

        if elev_bound is None and problem_details:
            top_detail = max(problem_details, key=lambda d: d.danger_rating or 0)
            elev_bound = top_detail.elevation_bound

        activity = matched_props.get("avalancheActivity", {}) or {}
        snowpack = matched_props.get("snowpackStructure", {}) or {}
        tendency_raw = matched_props.get("tendency") or []
        tendency_comment = (
            tendency_raw[0].get("comment")
            if isinstance(tendency_raw, list) and tendency_raw and isinstance(tendency_raw[0], dict)
            else None
        )
        valid_time = matched_props.get("validTime", {}) or {}

        bulletin = SLFAvalancheBulletin(
            region_id=region_id,
            region_name=region_name,
            danger_rating=danger_num,
            subdivision=subdivision,
            elevation_bound=elev_bound,
            aspects=sorted(aspects_set),
            problems=problems,
            problem_details=problem_details,
            danger_description=activity.get("comment") or activity.get("highlights"),
            snowpack_stability=snowpack.get("comment") or snowpack.get("highlights"),
            tendency=tendency_comment,
            valid_from=valid_time.get("startTime"),
            valid_until=valid_time.get("endTime"),
            bulletin_url="https://www.slf.ch/en/avalanche-bulletin-and-snow-situation.html",
        )
        return bulletin, warnings
    except Exception as exc:
        warnings.append(f"SLF bulletin error: {exc}")
        return None, warnings
    finally:
        if own_client:
            client.close()
