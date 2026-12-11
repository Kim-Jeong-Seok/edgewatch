"""신호 필터 (1€ 필터)."""
import math


class OneEuro:
    """1€ 필터 (Casiez 2012). 값이 거의 안 변할 때는 컷오프를 낮춰 떨림을 꽉 잡고, 빠르게 변하기 시작하면 컷오프를 올려 바로 따라감.
    cutoff = min_cutoff + beta × |변화율(저역통과한 것)|. 샘플 간격이 일정하지 않아도 됨(시각으로 계산)."""
    __slots__ = ("mc", "beta", "dc", "x", "dx", "t")

    def __init__(self, min_cutoff, beta, d_cutoff=1.0):
        self.mc, self.beta, self.dc = min_cutoff, beta, d_cutoff
        self.x = self.dx = self.t = None

    @staticmethod
    def _a(dt, fc):
        tau = 1.0 / (2 * math.pi * fc)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x, t):
        if self.t is None:
            self.x, self.dx, self.t = x, 0.0, t
            return x
        dt = t - self.t
        if dt <= 0:
            return self.x
        self.dx += self._a(dt, self.dc) * ((x - self.x) / dt - self.dx)
        self.x += self._a(dt, self.mc + self.beta * abs(self.dx)) * (x - self.x)
        self.t = t
        return self.x
