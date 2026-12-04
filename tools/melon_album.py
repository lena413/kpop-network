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


def split_track_descriptions(desc):
    """앨범 소개의 TRACK LIST 부분을 곡 번호별 설명으로 나눈다."""
    # 제목 앞뒤에 기호가 붙는 경우도 허용: <TRACK LIST>, [TRACK LIST], ◼ TRACK LIST, 【트랙리스트】 등
    m = re.search(r"\n[^\w\n]*(TRACK\s*LIST|트랙\s*리스트)[^\w\n]*\n", desc, re.I)
    if not m:
        return desc, {}
    intro, rest = desc[:m.start()].strip(), desc[m.end():]
    by_no = {}
    current = None
    for line in rest.split("\n"):
        head = re.match(r"^\s*(\d{1,2})\s*[.)]\s*(.+)$", line)
        if head:
            current = int(head.group(1))
            by_no[current] = {"heading": head.group(2).strip(), "lines": []}
        elif current is not None and line.strip():
            by_no[current]["lines"].append(line.strip())
    return intro, {k: "\n".join(v["lines"]) for k, v in by_no.items()}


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
    intro, per_track = split_track_descriptions(desc)

    tracks = parse_tracks(s)
    multi_cd = len({t["cd"] for t in tracks}) > 1
    for t in tracks:
        # 곡별 설명은 CD가 하나일 때만 번호로 매칭 (여러 CD면 번호가 겹칠 수 있음)
        if not multi_cd:
            t["description"] = per_track.get(t["no"], "")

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
        "track_list_raw": "",
        "tracks": tracks,
    }
    if multi_cd and per_track:
        # 여러 CD면 자동 매칭하지 않고 원문을 그대로 넘겨 사람이/Claude가 판단
        out["track_list_raw"] = desc[len(intro):].strip()

    os.makedirs(CACHE_DIR, exist_ok=True)
    path = os.path.normpath(os.path.join(CACHE_DIR, "melon_{}.json".format(album_id)))
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(path)


if __name__ == "__main__":
    main()
