"""멜론 앨범 페이지에서 곡 추가에 필요한 정보를 뽑아 JSON으로 저장한다.

사용법:
    python tools/melon_album.py <멜론 앨범 URL 또는 albumId>

결과: .cache/melon_<albumId>.json (UTF-8) 경로를 출력한다.
  - album, artist, release_date, year, melon_genres
  - tracks: [{no, cd, title, artists, is_title, description}]
  - album_intro: 앨범 소개 중 TRACK LIST 앞부분
  - has_track_descriptions: 곡별 설명이 있었는지

외부 라이브러리 없이 표준 라이브러리만 사용한다.
"""
import html
import json
import os
import re
import sys
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE_DIR = os.path.join(HERE, "..", ".cache")
UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/130.0 Safari/537.36")


def album_id_from(arg):
    m = re.search(r"albumId=(\d+)", arg)
    if m:
        return m.group(1)
    if arg.isdigit():
        return arg
    raise SystemExit("멜론 앨범 URL(albumId=...) 또는 albumId 숫자를 넣어주세요: " + arg)


def fetch(album_id):
    url = "https://www.melon.com/album/detail.htm?albumId=" + album_id
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept-Language": "ko-KR,ko;q=0.9"})
    with urllib.request.urlopen(req, timeout=20) as r:
        return r.read().decode("utf-8", errors="replace")


def to_text(fragment):
    x = re.sub(r"<br\s*/?>", "\n", fragment)
    x = re.sub(r"<[^>]+>", "", x)
    x = html.unescape(x).replace("\xa0", " ")
    lines = [re.sub(r"[ \t]+", " ", l).strip() for l in x.split("\n")]
    text = "\n".join(lines)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def one_line(fragment):
    return " ".join(to_text(fragment).split())


def parse_meta(s):
    meta = {}
    m = re.search(r'<dl class="list">(.*?)</dl>', s, re.S)
    if m:
        for dt, dd in re.findall(r"<dt>(.*?)</dt>\s*<dd>(.*?)</dd>", m.group(1), re.S):
            meta[one_line(dt)] = one_line(dd)
    return meta


def parse_tracks(s):
    tracks = []
    for cd, row in re.findall(r'<tr data-group-items="(cd\d+)">(.*?)</tr>', s, re.S):
        no = re.search(r'<span class="rank ">\s*(\d+)\s*</span>', row)
        title = re.search(r'title="[^"]*? 재생"[^>]*>(.*?)</a>', row, re.S)
        if not title:  # 재생 불가 곡: 곡정보 버튼의 title 속성에서 가져옴
            title = re.search(r'title="(.*?) 곡정보"', row)
        artist_div = re.search(r'<div class="ellipsis rank02">(.*?)</div>', row, re.S)
        artists = []
        if artist_div:
            visible = re.sub(r'<span class="checkEllipsis".*?</span>', "", artist_div.group(1), flags=re.S)
            artists = [one_line(a) for a in re.findall(r"goArtistDetail[^>]*>(.*?)</a>", visible, re.S)]
        tracks.append({
            "no": int(no.group(1)) if no else len(tracks) + 1,
            "cd": cd,
            "title": one_line(title.group(1)) if title else "",
            "artists": artists,
            "is_title": 'class="bullet_icons title"' in row,
            "description": "",
        })
    return tracks


def norm_title(s):
    """제목 비교용: 아포스트로피 종류, 공백, 대소문자, 뒤에 붙는 타이틀 표시를 무시한다."""
    s = s.replace("′", "'").replace("’", "'").replace("‘", "'")
    s = re.sub(r"\s*[-*(\[]?\s*(타이틀곡?|title(\s*track)?)\s*[)\]]?\s*$", "", s, flags=re.I)
    return " ".join(s.split()).casefold()


def split_track_descriptions(desc, tracks):
    """앨범 소개의 TRACK LIST 부분을 곡별 설명으로 나눈다.

    곡 제목 줄은 두 가지 모두 알아본다.
      - 번호가 붙은 줄: "1. Angel Bite *타이틀곡"   → ("no", 1)
      - 번호 없이 트랙 목록의 제목과 같은 줄: "FEVER" → ("title", norm_title)
    반환: (intro, {key: 설명}, raw) — raw 는 곡별로 나누지 못했을 때의 TRACK LIST 원문.
    """
    # TRACK LIST 가 줄 끝에 있으면 인정: <TRACK LIST>, ◼ TRACK LIST, "IVE EP <Looks Can Kill> TRACKLIST" 등
    m = re.search(r"\n[^\n]*?(TRACK\s*LIST|트랙\s*리스트)[^\w\n]*\n", desc, re.I)
    if not m:
        return split_inline(desc, tracks)
    intro, rest = desc[:m.start()].strip(), desc[m.end():]
    titles = {norm_title(t["title"]) for t in tracks if t["title"]}
    sections = {}
    current = None
    for line in rest.split("\n"):
        text = line.strip()
        head = re.match(r"^(\d{1,2})\s*[.)]\s*(.+)$", text)
        if not head:
            # 마침표 없는 번호("01 Looks Can Kill *Title")는 뒤가 실제 트랙 제목으로 시작할 때만 인정
            bare = re.match(r"^(\d{1,2})\s+(.+)$", text)
            if bare and any(norm_title(bare.group(2)).startswith(t) for t in titles):
                head = bare
        # 같은 곡 제목이 다시 나오면(설명 뒤에 크레딧 블록이 반복되는 경우) 지우지 않고 이어 붙인다
        if head:
            current = ("no", int(head.group(1)))
            sections.setdefault(current, [])
        elif text and norm_title(text) in titles:
            current = ("title", norm_title(text))
            sections.setdefault(current, [])
        elif current is not None and text:
            sections[current].append(text)
    per_track = {k: "\n".join(v) for k, v in sections.items() if v}
    if not per_track:
        return split_inline(desc, tracks)
    return intro, per_track, ""


def title_pattern(title):
    """제목을 본문에서 찾기 위한 정규식: 아포스트로피 종류와 공백 차이를 허용한다."""
    parts = []
    for ch in title:
        if ch in "'’‘′":
            parts.append("['’‘′]")
        elif ch.isspace():
            parts.append(r"\s+")
        else:
            parts.append(re.escape(ch))
    return "".join(parts)


def split_inline(desc, tracks):
    """줄바꿈 없이 한 문단으로 된 트랙 리스트용: '01. Off The Record ...' 처럼
    '번호 + 실제 트랙 제목'이 나오는 위치를 찾아 그 사이를 곡별 설명으로 자른다."""
    tl = re.search(r"(TRACK\s*LIST|트랙\s*리스트)", desc, re.I)
    base = tl.end() if tl else 0
    found = []
    for t in tracks:
        if not t["title"]:
            continue
        pat = r"(?<!\d)0?%d\s*[.)]?\s+%s" % (t["no"], title_pattern(t["title"]))
        mm = re.search(pat, desc[base:], re.I)
        if mm:
            found.append((base + mm.start(), base + mm.end(), t["no"]))
    if not found:
        rest = desc[base:].strip() if tl else ""
        return (desc[:tl.start()].strip() if tl else desc), {}, rest
    found.sort()
    per_track = {}
    for i, (start, end, no) in enumerate(found):
        stop = found[i + 1][0] if i + 1 < len(found) else len(desc)
        text = re.sub(r"^\s*[-*]?\s*(타이틀곡?|title)\b", "", desc[end:stop], flags=re.I).strip()
        if text:
            per_track[("no", no)] = text
    intro = desc[:tl.start() if tl else found[0][0]].strip()
    return intro, per_track, ""


def main():
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    album_id = album_id_from(sys.argv[1])
    s = fetch(album_id)

    album = re.search(r'<div class="song_name">(.*?)</div>', s, re.S)
    album = re.sub(r"^앨범명\s*", "", one_line(album.group(1))) if album else ""
    artist = re.search(r'<div class="artist">(.*?)</div>', s, re.S)
    artist_names = re.findall(r'title="([^"]+?) - 페이지 이동"', artist.group(1)) if artist else []
    meta = parse_meta(s)

    desc_m = re.search(r'<div class="dtl_albuminfo" id="d_video_summary">(.*?)</div>\s*</div>', s, re.S)
    desc = to_text(desc_m.group(1)) if desc_m else ""
    tracks = parse_tracks(s)
    intro, per_track, raw = split_track_descriptions(desc, tracks)

    multi_cd = len({t["cd"] for t in tracks}) > 1
    for t in tracks:
        # 제목으로 찾은 설명이 우선. 번호 매칭은 CD가 하나일 때만 (여러 CD면 번호가 겹칠 수 있음)
        by_title = per_track.get(("title", norm_title(t["title"])), "")
        by_no = per_track.get(("no", t["no"]), "") if not multi_cd else ""
        t["description"] = by_title or by_no

    release = meta.get("발매일", "")
    out = {
        "album_id": album_id,
        "url": "https://www.melon.com/album/detail.htm?albumId=" + album_id,
        "album": album,
        "artist": ", ".join(dict.fromkeys(artist_names)) or one_line(artist.group(1)) if artist else "",
        "release_date": release,
        "year": release[:4] if re.match(r"\d{4}", release) else "",
        "melon_genres": meta.get("장르", ""),
        "has_track_descriptions": any(t["description"] for t in tracks),
        "album_intro": intro,
        "track_list_raw": raw,
        "tracks": tracks,
    }
    if per_track and not all(t["description"] for t in tracks):
        # 일부 곡만 매칭됐으면(여러 CD 번호 겹침, 제목 표기 차이 등) 원문도 같이 넘겨 직접 확인하게 한다
        out["track_list_raw"] = desc[len(intro):].strip()

    os.makedirs(CACHE_DIR, exist_ok=True)
    path = os.path.normpath(os.path.join(CACHE_DIR, "melon_{}.json".format(album_id)))
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(path)


if __name__ == "__main__":
    main()
