"""H3 프롬프트를 산문 한 덩어리가 아니라 섹션이 있는 구조체로 쓴다.

**무엇을 푸는가.** 조각을 이어 붙이는 씬에서 반복해서 깨진 것이 셋이고, 전부 같은
원인이다 — 조각마다 의상이 바뀐다, 인물이 하나 더 생긴다, 중간에 만든 배경 요소가
끝 프레임에서 지워진다. "무엇이 끝까지 유지돼야 하는가"를 산문 어딘가에 녹여 쓰고
조각마다 손으로 다시 쓰다가 빠뜨려서 생기는 일이다.

**어떻게 푸는가.** 두 가지다.

1. 섹션을 나눈다. 비어 있는 칸은 눈에 보이지만, 산문에서 빠진 문장은 안 보인다.
2. 인물 정의와 유지 조건을 **씬 수준에 한 번만** 쓴다. `build_shot()` 이 모든 조각의
   프롬프트 앞에 그대로 붙이므로, 조각마다 다시 쓰지 않는다. 다시 쓰지 않는 것은
   빠뜨릴 수가 없다.

섹션 이름과 순서는 사용자가 올린 참고 워크플로(minimaxh3_20260823_00025_.json)의
프롬프트 형식에서 가져왔다. 거기서 `retention_analysis` 가 인물별로 한 칸씩 따로
있는 것을 보고 이 모듈을 만들었다.

산문 프롬프트(`shots[i]["prompt"]`)는 그대로 계속 쓸 수 있다. 구조체 필드가 하나라도
있을 때만 이쪽 경로로 간다.
"""

from dataclasses import dataclass, field

# 참고 워크플로의 섹션 순서. 바꾸지 말 것 — 모델이 이 순서로 학습된 형식을 본다.
SECTIONS = ("subject_definitions", "summary", "retention_analysis",
            "detailed_description", "overall_soundscape", "non_diegetic_music")


@dataclass
class Subject:
    """씬 내내 같아야 하는 대상 하나.

    `definition` 은 누구/무엇인가, `retention` 은 **무엇이 변하면 안 되는가**다. 둘을
    가르는 게 요점이라, 정의에 "빨간 원피스를 입은 여자"라고만 쓰고 유지 조건을 비워
    두면 조각 3에서 원피스 색이 바뀌어도 프롬프트상으로는 모순이 없다.

    ★`retention` 은 **정지가 아니라 동일성**이다. 가르는 기준은 움직임의 유무가 아니라
      **샷이 장소를 옮기는가**다.

      - **장소가 고정된 샷** — 움직임은 얼마든지 있어도 된다(참고 워크플로도 산들바람이
        머리카락을 날리고 카메라가 천천히 밀고 들어가는 물가 장면이었다). 여기서는
        인물에도 장소에도 유지 조건을 걸 수 있다. 화면 안의 것들이 움직일 뿐 계속 거기
        있기 때문이다.
      - **장소를 옮기는 샷**(따라가는 카메라, 달리는 인물) — **배경에 유지 조건을 걸지
        말 것.** 지나쳐 온 것이 화면 밖으로 나가는 게 정상인데 "시작에 있던 배경 요소는
        끝에도 있다"를 걸면 모델이 전진을 포기한다(실측: 제자리 뛰기 + 중간에 만든
        요소를 끝에서 삭제). 거기서 필요한 것은 유지가 아니라 **경계마다 다른
        지형지물**이다 — h3_scene 주석 ⑥.

      인물 쪽(의상·머리·소지품·인원수)은 어느 경우든 걸어도 된다. 장소를 옮겨도 사람이
      바뀌지는 않는다.
    """
    definition: str
    retention: str = ""
    picture: str = ""          # 이 대상이 어느 참조 그림인지 (비우면 줄이 안 나감)
    name: str = ""             # 비우면 "Subject N" 으로 자동


def _numbered(subjects):
    out = []
    for i, s in enumerate(subjects, 1):
        if isinstance(s, dict):
            s = Subject(**s)
        out.append((s.name or f"Subject {i}", i, s))
    return out


def build(subjects=(), summary="", description="", soundscape="", music="",
          tail=""):
    """섹션들을 참고 워크플로의 순서대로 이어 붙인다. 빈 섹션은 통째로 생략한다.

    `tail` 은 섹션 바깥에 붙는 꼬리(조각의 시작/끝 상태처럼 이 조각에만 해당하는 것).
    """
    subs = _numbered(subjects)
    parts = []

    if subs:
        lines = ["subject_definitions"]
        for name, n, s in subs:
            lines.append(f"<{name}>: {s.definition}")
            if s.picture:
                lines.append(f"<Picture {n}>: {s.picture}")
        parts.append("\n".join(lines))

    if summary:
        parts.append("summary\n" + summary)

    held = [(name, s) for name, _, s in subs if s.retention]
    if held:
        parts.append("retention_analysis\n" +
                     "\n".join(f"<{name}>: {s.retention}" for name, s in held))

    if description:
        parts.append("detailed_description\n" + description)
    if soundscape:
        parts.append("overall_soundscape\n" + soundscape)
    if music:
        parts.append("non_diegetic_music\n" + music)

    # 꼬리는 **자기 문단**이어야 한다. 그냥 이어 붙이면 마지막 섹션(non_diegetic_music)의
    # 값에 들러붙어 "none The clip starts with…" 처럼 음악 지시가 오염된다.
    if tail:
        parts.append(tail.strip())
    return "\n\n".join(parts)


def is_structured(cfg, i):
    """씬 설정의 조각 i 가 구조체 경로를 쓰는가. 아니면 산문 `prompt` 를 쓴다."""
    shot = cfg["shots"][i]
    return bool(cfg.get("subjects") or shot.get("summary") or shot.get("description")
                or shot.get("soundscape") or shot.get("music"))


def build_shot(cfg, i, tail=""):
    """씬 설정 + 조각 번호 → 그 조각의 프롬프트.

    **인물(`subjects`)과 사운드 기본값은 씬 수준**, 요약·묘사는 조각 수준이다. 조각에서
    `soundscape`/`music` 을 주면 그 조각만 덮어쓴다.
    """
    shot = cfg["shots"][i]
    return build(
        subjects=cfg.get("subjects", []),
        summary=shot.get("summary", ""),
        description=shot.get("description", "") or shot.get("prompt", ""),
        soundscape=shot.get("soundscape", cfg.get("soundscape", "")),
        music=shot.get("music", cfg.get("music", "")),
        tail=tail,
    )


def missing(cfg):
    """채우면 좋을 빈 칸. 막지는 않는다 — 비어 있는 게 맞는 경우가 있다.

    돌려주는 것은 사람이 읽을 문장 목록. 씬을 돌리기 전에 찍어 주면, 유지 조건을
    안 쓴 채로 다섯 조각을 만들고 나서 발견하는 일을 막는다.
    """
    out = []
    subs = _numbered(cfg.get("subjects", []))
    if not subs:
        out.append("subjects 가 비어 있다 — 조각 사이에 유지돼야 할 대상이 정의되지 않았다")
    for name, _, s in subs:
        if not s.retention:
            out.append(f"<{name}> 에 retention 이 없다 "
                       f"— 이 대상의 무엇이 변하면 안 되는지가 프롬프트에 안 들어간다")
    for i, shot in enumerate(cfg.get("shots", [])):
        if not (shot.get("description") or shot.get("prompt")):
            out.append(f"조각 {i} 에 description(또는 prompt)이 없다")
    return out
