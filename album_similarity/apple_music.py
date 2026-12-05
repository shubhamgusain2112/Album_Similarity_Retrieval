"""Apple Music source for the query pipeline.

Apple's public iTunes Search API (no key) gives an album's tracklist, a 30 s preview per
track and the album's genre name. This module turns that into the album dictionary that
query_pipeline.load_album_input expects, with each preview saved as a local WAV file, so
the previews go through the same MertEncoder, cache, aggregation and retrieve() as any
other external album. FMA Medium is itself 30 s clips, so the audio lengths match.

Previews are AAC (.m4a). ffmpeg converts them to float WAV at their own sample rate and
channel count; MertEncoder then does mono + resampling with librosa (soxr_hq), the same
steps the FMA tracks went through. WAVs are kept under preview_dir (gitignored) so the
embedding cache, which is keyed by file content, can be reused.

CLI use, in configs/query_pipeline.yaml:

    input:
      source: apple_music
      adapter: album_similarity.apple_music:provider
      url: https://music.apple.com/us/album/<name>/<id>
"""
import json
import re
import shutil
import subprocess
import urllib.parse
import urllib.request
from pathlib import Path

from album_similarity.representation import _sort_id

SOURCE = "apple_music"
LOOKUP_URL = "https://itunes.apple.com/lookup"
SEARCH_URL = "https://itunes.apple.com/search"
DEFAULT_COUNTRY = "us"
DEFAULT_GENRE_MAP = "configs/apple_genres.yaml"
DEFAULT_PREVIEW_DIR = "outputs/query_cache/apple_music"
USER_AGENT = "album-similarity/0.1 (Leiden University research demo)"

_ALBUM_LINK = re.compile(
    r"(?:music|itunes)\.apple\.com/(?:(?P<country>[a-z]{2})/)?album/(?:[^/?#]+/)?(?:id)?(?P<id>\d+)",
    re.IGNORECASE)


# --- Apple Music metadata -----------------------------------------------------------

def parse_album_link(text):
    """Return (album ID, storefront or None) for an Apple Music album link or a bare
    numeric ID, or None when the text is neither (the UI treats it as a search)."""
    text = (text or "").strip()
    if text.isdigit():
        return text, None
    match = _ALBUM_LINK.search(text)
    if match is None:
        return None
    country = match.group("country")
    return match.group("id"), country.lower() if country else None


def fetch_json(url, params, timeout=15):
    """GET a JSON endpoint; network errors surface as OSError, bad JSON as ValueError."""
    request = urllib.request.Request(f"{url}?{urllib.parse.urlencode(params)}",
                                     headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def download(url, path, timeout=30):
    """Save one URL to path."""
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        Path(path).write_bytes(response.read())


def _album_record(item):
    return {
        "album_id": str(item["collectionId"]),
        "title": item.get("collectionName", ""),
        "artist": item.get("artistName", ""),
        "artist_id": str(item.get("artistId", "") or ""),
        "genre": item.get("primaryGenreName", ""),
        "track_count": int(item.get("trackCount", 0) or 0),
        "release_date": (item.get("releaseDate") or "")[:10],
        "artwork_url": (item.get("artworkUrl100") or "").replace("100x100bb", "600x600bb"),
        "url": item.get("collectionViewUrl", ""),
    }


def search_albums(term, country=DEFAULT_COUNTRY, limit=10, fetch=None):
    """Albums matching a free-text search, in Apple's order."""
    data = (fetch or fetch_json)(SEARCH_URL, {"term": term, "media": "music", "entity": "album",
                              "country": country, "limit": int(limit)})
    return [_album_record(item) for item in data.get("results", [])
            if item.get("wrapperType") == "collection" and item.get("collectionId")]


def lookup_album(album_id, country=DEFAULT_COUNTRY, fetch=None):
    """Return {"album": {...}, "tracks": [...]}, tracks in disc/track order.

    Music videos are dropped. Songs without a preview are kept with preview_url "" so the
    pipeline can report how many of the album's tracks were actually used.
    """
    data = (fetch or fetch_json)(LOOKUP_URL, {"id": str(album_id), "entity": "song", "country": country, "limit": 200})
    results = data.get("results", [])
    albums = [r for r in results if r.get("wrapperType") == "collection" and r.get("collectionId")]
    if not albums:
        raise ValueError(f"no Apple Music album with ID {album_id} in the '{country}' storefront")
    tracks = [{
        "track_id": str(r["trackId"]),
        "title": r.get("trackName", ""),
        "disc": int(r.get("discNumber", 1) or 1),
        "number": int(r.get("trackNumber", 0) or 0),
        "preview_url": r.get("previewUrl") or "",
    } for r in results if r.get("wrapperType") == "track" and r.get("kind") == "song" and r.get("trackId")]
    tracks.sort(key=lambda t: (t["disc"], t["number"], _sort_id(t["track_id"])))
    if not tracks:
        raise ValueError(f"Apple Music album {album_id} lists no songs")
    return {"album": _album_record(albums[0]), "tracks": tracks}


# --- genres -------------------------------------------------------------------------

def _key(name):
    return re.sub(r"[^a-z0-9]+", "", str(name).casefold())


def load_genre_map(path):
    """{normalized Apple genre: [FMA genre names]} from configs/apple_genres.yaml."""
    import yaml
    path = Path(path)
    if not path.is_file():
        return {}
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return {_key(apple): [str(name) for name in fma or []]
            for apple, fma in (data.get("apple_to_fma") or {}).items()}


def translate_genre(apple_genre, genre_map):
    """FMA genre names for one Apple genre. An unlisted genre is passed through as is, so
    an FMA genre with the same name still matches; the pipeline warns about the rest."""
    if not apple_genre:
        return []
    return list(genre_map.get(_key(apple_genre), [apple_genre]))


def unknown_mapped_names(genre_map, genre_rows):
    """FMA names in the mapping file that genres.csv doesn't have (typos, renamed genres)."""
    known = {row["name"].casefold() for row in genre_rows}
    return sorted({n for names in genre_map.values() for n in names if n.casefold() not in known})


# --- audio --------------------------------------------------------------------------

def to_wav(source, target):
    """Convert an Apple preview to float WAV, keeping its sample rate and channels."""
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg is required to decode Apple Music previews (AAC)")
    result = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(source), "-vn", "-map_metadata", "-1",
         "-fflags", "+bitexact", "-flags:a", "+bitexact", "-c:a", "pcm_f32le", str(target)],
        capture_output=True, check=False)
    if result.returncode != 0 or not Path(target).is_file():
        raise ValueError(f"ffmpeg could not decode {Path(source).name}: "
                         f"{result.stderr.decode(errors='replace').strip()[:200]}")


def fetch_previews(tracks, preview_dir, fetch=None, convert=None, progress=None):
    """Download and convert every available preview into preview_dir/<track_id>.wav.

    Args:
        tracks: Track records from lookup_album.
        preview_dir: Directory for this album's WAV files; existing files are reused.
        fetch, convert: Download and conversion functions; default download and to_wav.
        progress: Optional callable (done, total, track title).

    Returns:
        ({track_id: WAV file name, or None when unavailable}, [warning strings]).
    """
    fetch, convert = fetch or download, convert or to_wav
    preview_dir = Path(preview_dir)
    preview_dir.mkdir(parents=True, exist_ok=True)
    names, warnings = {}, []
    for done, track in enumerate(tracks, start=1):
        if progress:
            progress(done, len(tracks), track["title"])
        tid, wav = track["track_id"], preview_dir / f"{track['track_id']}.wav"
        names[tid] = None
        if not track["preview_url"]:
            warnings.append(f"no Apple preview for track {track['number']} ({track['title']})")
            continue
        if not wav.is_file():
            clip = preview_dir / f"{tid}.m4a"
            try:
                fetch(track["preview_url"], clip)
                convert(clip, wav)
            except (OSError, ValueError, RuntimeError) as exc:
                wav.unlink(missing_ok=True)
                warnings.append(f"preview for track {track['number']} ({track['title']}) failed: {exc}")
                continue
            finally:
                clip.unlink(missing_ok=True)
        names[tid] = wav.name
    return names, warnings


# --- query-pipeline adapter ---------------------------------------------------------

def album_payload(info, country, audio_files, base_dir, genre_names):
    """The album dictionary load_album_input expects. Tracks without audio stay listed
    without audio_path, so the pipeline counts them as declared but unusable."""
    album = info["album"]
    return {
        "source": SOURCE,
        "album_id": album["album_id"],
        "title": album["title"],
        "source_url": album["url"],
        "artwork_url": album["artwork_url"],
        "release_date": album["release_date"],
        "storefront": country,
        "artist_names": [album["artist"]] if album["artist"] else [],
        "source_artist_ids": [album["artist_id"]] if album["artist_id"] else [],
        "genre_names": list(dict.fromkeys(genre_names)),
        "tracks": [{"track_id": t["track_id"], **({"audio_path": audio_files[t["track_id"]]}
                                                  if audio_files.get(t["track_id"]) else {})}
                   for t in info["tracks"]],
        "base_dir": str(Path(base_dir).resolve()),
    }


def clear_previews(project_root, preview_dir=DEFAULT_PREVIEW_DIR):
    """Delete all downloaded previews (the UI calls this when it quits). Embeddings stay in
    the query cache, so reopening an album re-downloads its previews but skips MERT.

    Returns:
        True when a preview folder was deleted.
    """
    root = Path(project_root).resolve()
    target = (root / preview_dir).resolve()
    if target == root or not target.is_relative_to(root) or not target.is_dir():
        return False
    shutil.rmtree(target, ignore_errors=True)
    return True


def preview_dir_for(project_root, input_config, country, album_id):
    root = Path(project_root)
    return root / input_config.get("preview_dir", DEFAULT_PREVIEW_DIR) / country / album_id


def provider(input_config, project_root):
    """query_pipeline provider: input_config needs url (an Apple Music album link) or
    album_id; optional country, preview_dir and genre_map (both relative to the root)."""
    parsed = parse_album_link(str(input_config.get("url") or input_config.get("album_id") or ""))
    if parsed is None:
        raise ValueError("apple_music input needs url (an Apple Music album link) or a numeric album_id")
    album_id, link_country = parsed
    country = str(input_config.get("country") or link_country or DEFAULT_COUNTRY).lower()
    info = lookup_album(album_id, country)
    genre_map = load_genre_map(Path(project_root) / input_config.get("genre_map", DEFAULT_GENRE_MAP))
    directory = preview_dir_for(project_root, input_config, country, album_id)
    files, warnings = fetch_previews(info["tracks"], directory)
    for warning in warnings:
        print(f"apple_music: {warning}")
    return album_payload(info, country, files, directory, translate_genre(info["album"]["genre"], genre_map))