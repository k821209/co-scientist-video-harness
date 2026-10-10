"""MiniMax-H3 가 받아들이는 값의 형식 제약.

프레임 수와 해상도는 아무 값이나 되지 않는다. 그런데 어느 값이 되는지가 코드 곳곳에
상수로 흩어져 있으면 "왜 이 길이는 되고 저 길이는 안 되나"를 매번 다시 알아내게 된다.
규칙 자체를 여기 한 곳에 둔다.
"""

FPS = 24

# 프레임 수는 17k+5 다. 잠재 시간축이 17프레임 블록으로 끊기고 그 위에 5프레임 오프셋이
# 얹힌다. 문서화된 학습 범위 124~362 의 **양 끝이 모두** 이 식을 만족하는 것이 근거다:
#   124 = 17·7 + 5,  362 = 17·21 + 5
# 참고 워크플로(minimaxh3_20260823_00025_.json)도 같은 식을 노드로 계산하고 있었다:
#   max(5, round(a*24)) + (5 - (max(5, round(a*24)) % 17)) % 17
PERIOD, PHASE = 17, 5
LEN_MIN, LEN_MAX = 124, 362
DEFAULT_LEN = LEN_MIN      # 5.2초. 길수록 재생성이 잦다(h3_scene 주석의 실측 참고)

# 해상도는 32 의 배수여야 한다.
DIM_MULTIPLE = 32


def snap_length(n):
    """가장 가까운 유효 프레임 수로 **올림**. 이미 유효하면 그대로."""
    n = max(PHASE, int(n))
    return n + (PHASE - n % PERIOD) % PERIOD


def frames_for(seconds, fps=FPS):
    """초 → 프레임 수. `--length` 를 손으로 고르는 대신 길이로 말할 수 있게 한다.

    ★학습 범위로 자르지 않는다. 3초를 달라면 73프레임을 돌려주고, 그게 LEN_MIN 보다
      짧다는 판단은 `in_range()` 로 따로 한다 — 범위 밖도 돌아가기는 하므로 여기서
      조용히 124 로 늘리면 호출자가 의도한 길이가 아닌 영상이 나온다.
    """
    return snap_length(round(seconds * fps))


def in_range(n):
    return LEN_MIN <= int(n) <= LEN_MAX


def seconds_for(n, fps=FPS):
    return n / float(fps)


def is_valid_length(n):
    return int(n) % PERIOD == PHASE


def check_length(n, warn=None):
    """유효하면 그대로, 아니면 올림한 값. `warn` 에 알려 준다(기본 stderr).

    조용히 고치지 않는 이유: 길이를 바꾸면 길이가 바뀐다. 호출자가 5.0초를 의도했는데
    5.2초가 나오는 것은 알아야 할 일이다.
    """
    n = int(n)
    if is_valid_length(n):
        return n
    fixed = snap_length(n)
    msg = (f"length {n} 은 H3 가 받는 값이 아니다(17k+5). {fixed} 로 올린다 "
           f"— {seconds_for(n):.2f}초 → {seconds_for(fixed):.2f}초")
    if warn is None:
        import sys
        print(f"주의: {msg}", file=sys.stderr)
    else:
        warn(msg)
    return fixed


def snap_dim(x, multiple=DIM_MULTIPLE):
    """해상도 한 변을 배수로 **올림**."""
    x = max(multiple, int(x))
    return -(-x // multiple) * multiple


def dims_for(megapixels, aspect, multiple=DIM_MULTIPLE):
    """목표 화소수 + 가로세로비 → (w, h), 둘 다 배수로 올림.

    `aspect` 는 "16:9" 또는 (16, 9). 올림이라 실제 화소수는 목표보다 조금 커진다.

    ★참고 워크플로의 ResolutionSelector 노드와 **값이 완전히 같지는 않다.** 그쪽 표는
      0.98MP → 1344×768, 1.0MP → 1376×768 처럼 한 가지 반올림 규칙으로 설명되지 않아,
      표를 흉내 내는 대신 여기서는 '면적 보존 + 32 올림'이라는 명시적 규칙을 쓴다.
      그 노드는 우리 설치에 없으므로 어차피 코드로 대신해야 한다.
    """
    if isinstance(aspect, str):
        aw, ah = (float(v) for v in aspect.replace("/", ":").split(":"))
    else:
        aw, ah = (float(v) for v in aspect)
    ratio = aw / ah
    h = (float(megapixels) * 1e6 / ratio) ** 0.5
    return snap_dim(h * ratio, multiple), snap_dim(h, multiple)
