"""songs_tagged.csv 검사 스크립트.

오류(error)  : 빌드를 중단해야 하는 문제 → 종료 코드 1
경고(warning): 오타일 수도, 의도한 새 값일 수도 있는 것 → 알리기만 함

ARTIST_COLORS / GENRE_FAMILY 는 make_graph.py 를 실행하지 않고 코드에서 읽어오고,
무드 리스트는 prompt.txt 의 [무드 리스트] 에서 읽어온다.

사용법: python validate.py [csv 경로]
"""
import ast
import csv
import os
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "songs_tagged.csv")
GRAPH_PY = os.path.join(HERE, "make_graph.py")
PROMPT_TXT = os.path.join(HERE, "prompt.txt")

REQUIRED_COLUMNS = [
    "song_id", "artist", "album", "year", "title",
    "main_genre", "sub_genre_1", "sub_genre_2",
    "brightness", "energy", "mood_1", "mood_2", "bpm", "note",
]

IN_ACTIONS = os.environ.get("GITHUB_ACTIONS") == "true"


def load_dicts_from_graph_py():
    """make_graph.py 에서 ARTIST_COLORS, GENRE_FAMILY 딕셔너리 리터럴을 읽는다."""
    with open(GRAPH_PY, encoding="utf-8") as f:
        tree = ast.parse(f.read())
    found = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            if isinstance(target, ast.Name) and target.id in ("ARTIST_COLORS", "GENRE_FAMILY"):
                found[target.id] = ast.literal_eval(node.value)
    return found.get("ARTIST_COLORS", {}), found.get("GENRE_FAMILY", {})


def load_moods_from_prompt():
    """prompt.txt 의 [무드 리스트] 다음 줄(쉼표 구분)을 읽는다."""
    with open(PROMPT_TXT, encoding="utf-8") as f:
        lines = [l.strip() for l in f]
    for i, line in enumerate(lines):
        if line == "[무드 리스트]":
            for nxt in lines[i + 1:]:
                if nxt:
                    return {m.strip() for m in nxt.split(",") if m.strip()}
    return set()


def main():
    errors = []
    warnings = []

    with open(CSV_PATH, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        header = reader.fieldnames or []
        rows = list(reader)

    missing = [c for c in REQUIRED_COLUMNS if c not in header]
    if missing:
        errors.append("필수 칼럼 없음: " + ", ".join(missing))
        return report(errors, warnings, len(rows))

    artist_colors, genre_family = load_dicts_from_graph_py()
    moods = load_moods_from_prompt()

    seen_ids = {}
    seen_songs = {}
    unknown_artists = defaultdict(list)
    unknown_genres = defaultdict(list)
    unknown_moods = defaultdict(list)

    for line_no, row in enumerate(rows, start=2):  # 1행은 헤더
        row = {k: (v or "").strip() for k, v in row.items() if k is not None}
        sid = row["song_id"]
        where = "{}행 [{} - {}]".format(line_no, row["artist"], row["title"])

        # ── 오류 ──
        if not sid:
            errors.append(where + ": song_id 비어 있음")
        elif sid in seen_ids:
            errors.append("{}: song_id {} 중복 ({}행과 같음)".format(where, sid, seen_ids[sid]))
        else:
            seen_ids[sid] = line_no

        for col in ("artist", "title", "main_genre"):
            if not row[col]:
                errors.append("{}: {} 비어 있음".format(where, col))

        for col in ("energy", "brightness"):
            v = row[col]
            if v and not (v.isdigit() and 1 <= int(v) <= 5):
                errors.append("{}: {} 값 '{}' (빈칸 또는 1~5 정수여야 함)".format(where, col, v))

        if row["bpm"] and not row["bpm"].isdigit():
            errors.append("{}: bpm 값 '{}' (빈칸 또는 정수여야 함)".format(where, row["bpm"]))

        if row["year"] and not (row["year"].isdigit() and len(row["year"]) == 4):
            errors.append("{}: year 값 '{}' (4자리 숫자여야 함)".format(where, row["year"]))

        # ── 경고 ──
        key = (row["artist"], row["title"], row["album"])
        if key in seen_songs:
            warnings.append("{}: 같은 아티스트·제목·앨범 곡이 {}행에도 있음".format(where, seen_songs[key]))
        else:
            seen_songs[key] = line_no

        # 합작곡("A, B, C")은 원래 기본 회색이므로 경고하지 않음
        if row["artist"] and "," not in row["artist"] and row["artist"] not in artist_colors:
            unknown_artists[row["artist"]].append(sid)

        for col in ("main_genre", "sub_genre_1", "sub_genre_2"):
            g = row[col]
            if g and g not in genre_family:
                unknown_genres[g].append(sid)

        for col in ("mood_1", "mood_2"):
            m = row[col]
            if m and moods and m not in moods:
                unknown_moods[m].append(sid)

    for name, ids in sorted(unknown_artists.items()):
        warnings.append("ARTIST_COLORS에 없는 아티스트 '{}' → 회색으로 표시됨 ({}곡)".format(name, len(ids)))
    for name, ids in sorted(unknown_genres.items()):
        warnings.append("GENRE_FAMILY에 없는 장르 '{}' → 장르 그룹 유사도 없음 (song_id {})".format(name, short(ids)))
    for name, ids in sorted(unknown_moods.items()):
        warnings.append("prompt.txt 무드 리스트에 없는 무드 '{}' (song_id {})".format(name, short(ids)))

    return report(errors, warnings, len(rows))


def short(ids, limit=5):
    return ", ".join(ids[:limit]) + (" 외 {}곡".format(len(ids) - limit) if len(ids) > limit else "")


def report(errors, warnings, n_rows):
    print("검사한 곡: {}곡 / 오류 {}개 / 경고 {}개".format(n_rows, len(errors), len(warnings)))
    for e in errors:
        print("::error::" + e if IN_ACTIONS else "[오류] " + e)
    for w in warnings:
        print("::warning::" + w if IN_ACTIONS else "[경고] " + w)

    summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary_path:
        with open(summary_path, "a", encoding="utf-8") as f:
            f.write("## CSV 검사 결과\n\n")
            f.write("곡 {}개 · 오류 {}개 · 경고 {}개\n\n".format(n_rows, len(errors), len(warnings)))
            for e in errors:
                f.write("- ❌ {}\n".format(e))
            for w in warnings:
                f.write("- ⚠️ {}\n".format(w))
            if not errors and not warnings:
                f.write("- ✅ 문제 없음\n")

    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
