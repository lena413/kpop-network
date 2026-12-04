"""검수가 끝난 곡들을 songs_tagged.csv 끝에 추가한다.

사용법:
    python tools/append_songs.py <rows.json> [--dry-run]

rows.json: 곡 객체 배열. song_id 는 넣지 않는다 (현재 최대값 + 1 부터 자동 부여).
    [{"artist": "...", "album": "...", "year": "2026", "title": "...",
      "main_genre": "...", "sub_genre_1": "", "sub_genre_2": "",
      "mood_1": "", "mood_2": ""}, ...]
    brightness / energy / bpm / note 는 생략하면 빈칸.

- 같은 artist + title 이 이미 CSV에 있으면 아무것도 쓰지 않고 중단한다.
- 기존 파일 형식(UTF-8 BOM, CRLF)을 유지한다.
"""
import csv
import io
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.normpath(os.path.join(HERE, "..", "songs_tagged.csv"))


def norm(s):
    return " ".join((s or "").split()).casefold()


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    dry_run = "--dry-run" in sys.argv
    if not args:
        raise SystemExit(__doc__)

    with open(args[0], encoding="utf-8") as f:
        new_rows = json.load(f)

    with open(CSV_PATH, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        header = reader.fieldnames
        rows = list(reader)

    existing = {(norm(r["artist"]), norm(r["title"])): r["song_id"] for r in rows}
    dupes = []
    for r in new_rows:
        key = (norm(r.get("artist")), norm(r.get("title")))
        if key in existing:
            dupes.append("{} - {} (기존 song_id {})".format(r.get("artist"), r.get("title"), existing[key]))
        unknown = set(r) - set(header)
        if unknown:
            raise SystemExit("CSV에 없는 칼럼: {} ({})".format(", ".join(sorted(unknown)), r.get("title")))
    if dupes:
        raise SystemExit("이미 있는 곡이라 중단했어요:\n  " + "\n  ".join(dupes))

    next_id = max(int(r["song_id"]) for r in rows if r["song_id"].isdigit()) + 1
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=header, lineterminator="\r\n")
    added = []
    for r in new_rows:
        row = {col: str(r.get(col, "") or "").strip() for col in header}
        row["song_id"] = str(next_id)
        writer.writerow(row)
        added.append("{}  {} - {}".format(next_id, row["artist"], row["title"]))
        next_id += 1

    if not dry_run:
        with open(CSV_PATH, "rb") as f:
            f.seek(-1, os.SEEK_END)
            needs_newline = f.read(1) != b"\n"
        with open(CSV_PATH, "a", encoding="utf-8", newline="") as f:
            if needs_newline:
                f.write("\r\n")
            f.write(out.getvalue())

    print(("[dry-run] " if dry_run else "") + "추가 {}곡:".format(len(added)))
    for a in added:
        print("  " + a)


if __name__ == "__main__":
    main()
