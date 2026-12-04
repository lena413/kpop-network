---
name: add-songs
description: 멜론 앨범 링크(melon.com/album/detail.htm?albumId=...)를 받아 앨범 소개 텍스트로 곡별 장르·무드를 추천하고, 사용자 검수 후 songs_tagged.csv에 추가·커밋·푸시한다. 사용자가 멜론 링크를 주거나 "곡 추가", "앨범 추가"를 요청할 때 사용.
---

# 곡 추가 (멜론 앨범 → 태깅 추천 → 검수 → 반영)

Claude가 먼저 태깅을 추천하고, **사람이 검수·수정한 뒤에만** CSV에 반영한다.
사용자가 "확정"이라고 하기 전에는 `songs_tagged.csv`, `make_graph.py`, `prompt.txt`를 수정하지 않는다.

모든 명령은 프로젝트 루트(`songs_tagged.csv`가 있는 폴더)에서 실행한다.
Windows 콘솔은 한글이 깨질 수 있으므로, 한글이 담긴 결과는 파일로 받아 Read 도구로 읽는다.

## 1. 준비

```
git pull --ff-only origin main
```
GitHub Actions가 `index.html`을 자동 커밋하므로 항상 먼저 pull 한다. 실패하면(로컬 변경 충돌 등) 멈추고 사용자에게 알린다.

## 2. 멜론 앨범 정보 가져오기

```
python tools/melon_album.py "<멜론 URL>"
```
출력된 `.cache/melon_<albumId>.json`을 Read로 읽는다. 들어있는 것:
- `album`, `artist`, `year`, `melon_genres`(멜론 분류, 참고용)
- `tracks[]`: `no`, `title`, `artists`, `is_title`(타이틀곡), `description`(곡별 설명)
- `album_intro`: 앨범 소개 앞부분
- `has_track_descriptions`: 곡별 설명이 있었는지
- `track_list_raw`: CD가 여러 장이라 자동 매칭하지 못한 곡별 설명 원문 (있으면 직접 대응시킨다)

스크립트가 실패하면(페이지 구조 변경, 접속 차단 등) 에러를 그대로 보여주고 멈춘다. 추측으로 곡 정보를 만들지 않는다.

## 3. 태깅 전에 확인할 것

1. **규칙과 목록**: `prompt.txt`를 읽는다. 태깅 규칙, 장르 리스트, 무드 리스트는 여기가 기준이다.
2. **장르 그룹**: `make_graph.py`의 `GENRE_FAMILY`, `ARTIST_COLORS`를 확인한다.
3. **이미 있는 곡**: `songs_tagged.csv`에서 같은 아티스트 + 제목(대소문자·공백 무시)을 찾는다. 있으면 태깅하지 않고 "이미 있음"으로 표시한다.
4. **제외 후보**: Inst., Instrumental, Sped Up, Remix, ver. 같은 버전 곡은 기본으로 제외 후보로 표시하고 사용자에게 넣을지 묻는다.
5. **아티스트 표기**: 멜론 표기를 그대로 쓴다(기존 CSV와 형식이 같다. 예: `IVE (아이브)`).
   - CSV에 이미 있는 아티스트와 표기가 조금 다르면(괄호, 띄어쓰기 등) 기존 표기를 따른다.
   - 곡 단위 `artists`가 여러 명이면 합작곡이다. 기존 관례대로 `A, B`처럼 쉼표로 잇는다.
6. **기준 맞추기**: 같은 아티스트의 기존 곡이 어떻게 태깅됐는지 몇 곡 훑어서 일관성을 맞춘다.

## 4. 태깅 추천

`prompt.txt` 규칙을 그대로 따른다. 요약:
- `main_genre` 1개. `sub_genre` 0~2개, `mood` 0~2개이고, 애매하면 비운다.
- 장르와 무드는 리스트에서 우선 고른다. 새 값은 실제로 쓰이는 일반적인 용어일 때만 쓴다.

판단 근거:
- **곡별 설명이 있으면 그걸 1순위로 쓴다.** 멜론 설명의 장르 표현(예: "댄스 펑크(Dance punk) 장르다")은 강한 근거다.
  - 리스트에 있으면 그대로 쓴다.
  - 리스트에 없으면, 실제 장르명이고 리스트의 어느 것과도 다르면 **신규 장르 후보**로 올린다.
  - 마케팅 용어에 가까운 표현(예: "Discoplug")은 설명의 사운드 묘사로 가장 가까운 기존 장르를 고른다.
- 무드는 설명의 분위기 묘사와 가사 내용을 보고 무드 리스트에서 고른다.
- 곡별 설명이 없으면 앨범 소개, 타이틀 여부, 제목만으로 추정하고 그 곡에 **"근거 약함"**을 표시한다. 근거가 너무 없으면 sub_genre와 mood를 비워도 된다.
- `brightness`, `energy`, `bpm`, `note`는 추천하지 않고 비워둔다. 사용자가 직접 채운다.

## 5. 검수 표 보여주기

대화에 아래 형식으로 보여준다. 근거는 설명에서 판단에 쓴 표현을 짧게 인용한다.

```
📀 투모로우바이투게더 — PERFECT STORM (2026)  · 곡별 설명 있음 · 6곡

| # | 제목 | main | sub1 | sub2 | mood1 | mood2 | 근거 |
|---|------|------|------|------|-------|-------|------|
| 1 | Higher Love | pop rock | electronic dance | | 강렬 | 벅참 | "강렬한 기타 루프", "댄스 펑크" |
...
```

표 아래에 해당 항목이 있을 때만 정리한다.
- **🆕 신규 장르:** 장르명, 근거, 제안 그룹(`GENRE_FAMILY`의 기존 그룹 중 하나, 없으면 "그룹 없음")
  - 기존 장르로 대체할 수 있으면 그 선택지도 함께 적는다.
- **🆕 신규 무드:** 무드 리스트에 없는 값을 쓴 경우
- **🎨 새 아티스트 색:** `ARTIST_COLORS`에 없는 아티스트(합작 제외)면 기존 색과 겹치지 않는 hex를 제안한다.
- **⏭ 제외:** 이미 있는 곡, 제외 후보 버전 곡
- **⚠️ 근거 약함:** 해당 곡 번호
- 마지막 줄: "energy·brightness는 비워둬요(그래프에서 3으로 처리). 수정할 곳을 말해주시거나 '확정'이라고 해주세요."

## 6. 수정 반영

사용자가 "3번 mood_2 서정으로", "Higher Love는 main을 dance punk로" 같이 말하면 반영하고, **바뀐 행만** 다시 보여준다. "확정"이라고 할 때까지 반복한다.

## 7. 확정 → 반영 → 푸시

1. 확정된 곡들을 `.cache/rows_<albumId>.json`으로 쓴다. song_id는 넣지 않는다.
   ```json
   [{"artist": "...", "album": "...", "year": "2026", "title": "...",
     "main_genre": "...", "sub_genre_1": "", "sub_genre_2": "", "mood_1": "", "mood_2": ""}]
   ```
   `album`은 멜론의 앨범명을 그대로 쓴다.
2. `python tools/append_songs.py .cache/rows_<albumId>.json --dry-run`으로 미리 보고, 이상 없으면 `--dry-run` 없이 실행한다. song_id 부여, 중복 검사, 파일 형식 유지는 스크립트가 한다. CSV를 직접 편집하지 않는다.
3. 확정된 신규 항목이 있으면 같이 수정한다.
   - 새 아티스트: `make_graph.py`의 `ARTIST_COLORS` 끝에 `"아티스트": "#hex",   # 새로 추가 (색 이름)`를 넣는다.
   - 새 장르: `make_graph.py`의 `GENRE_FAMILY` 끝에 `# ── 신규 곡 반영 추가분 (N차: <아티스트>) ──` 주석과 함께 넣는다. `prompt.txt` 장르 리스트의 해당 그룹 줄에도 넣는다.
   - 새 무드: `prompt.txt` 무드 리스트에 넣는다.
4. `python validate.py`를 실행한다.
   - 오류가 있으면 고치고, 고칠 수 없으면 멈추고 알린다.
   - 경고가 있으면, 사용자가 확정 때 그대로 두기로 한 것인지 확인한다.
5. `index.html`은 로컬에서 만들지 않는다. GitHub Actions가 만든다.
6. 커밋하고 푸시한다. 커밋 메시지는 `Add <아티스트> <앨범> (<N> tracks)` 형식이다.
   ```
   git add songs_tagged.csv make_graph.py prompt.txt
   git commit -m "..."
   git push origin main
   ```
7. `gh run list --workflow build.yml --limit 1`로 Actions 실행을 확인한다. 진행 중이면 `gh run watch <id> --exit-status`로 기다린다. 끝나면 `git pull --ff-only origin main`으로 자동 커밋된 `index.html`을 받는다.
8. 결과를 보고한다: 추가한 곡 수와 song_id 범위, 바꾼 설정(색, 장르 그룹), Actions 결과.

## 기존 곡 수정

"I AM 무드 바꿔줘"처럼 기존 곡을 고칠 때도 같은 원칙을 따른다.
- 해당 행을 찾아 현재 값과 수정안을 표로 보여준다.
- 확정되면 그 칸만 고친다. 다른 행이나 형식(BOM, CRLF)은 건드리지 않는다.
- 그다음 `validate.py`를 돌리고 커밋·푸시한다.
