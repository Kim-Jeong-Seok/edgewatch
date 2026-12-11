// 카메라 설치값(높이·하향 각도·화각·회전) ↔ 도로 위 보정 사각형 변환
// 가정: 핀홀 카메라, 정사각 픽셀, 광축 중심 = 화면 중심, 렌즈 왜곡 없음, 도로는 평평.
// 좌표: 카메라 바로 아래 바닥이 원점, X = 오른쪽(m), Y = 도로를 따라 멀어지는 쪽(m), Z = 위.
"use strict";
const CamModel = (() => {
  const rad = d => d * Math.PI / 180, deg = r => r * 180 / Math.PI;
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const norm = a => Math.hypot(...a);
  const add = (a, b, k = 1) => [a[0] + k * b[0], a[1] + k * b[1], a[2] + k * b[2]];

  // p: {height, tilt(수평 아래로 °), hfov(가로 화각 °), pan(오른쪽 +°), roll(°)}, w,h: 영상 크기(px)
  function camera(p, w, h) {
    const a = rad(p.tilt), ps = rad(p.pan || 0), ro = rad(p.roll || 0);
    const f = [Math.sin(ps) * Math.cos(a), Math.cos(ps) * Math.cos(a), -Math.sin(a)];  // 보는 방향
    const r0 = [Math.cos(ps), -Math.sin(ps), 0], d0 = cross(f, r0);                   // 화면 오른쪽, 아래
    const r = add(r0.map(v => v * Math.cos(ro)), d0, Math.sin(ro));
    const d = add(d0.map(v => v * Math.cos(ro)), r0, -Math.sin(ro));
    const fpx = (w / 2) / Math.tan(rad(p.hfov) / 2);
    return { C: [0, 0, p.height], f, r, d, fpx, cx: w / 2, cy: h / 2, w, h };
  }
  // 바닥 점(X,Y) → 화면 픽셀. 카메라 뒤쪽이면 null
  function project(cam, X, Y) {
    const v = [X - cam.C[0], Y - cam.C[1], -cam.C[2]], z = dot(v, cam.f);
    if (z <= 1e-6) return null;
    return [cam.cx + cam.fpx * dot(v, cam.r) / z, cam.cy + cam.fpx * dot(v, cam.d) / z];
  }
  // 화면 픽셀 → 바닥 점. 수평선 위(하늘)면 null
  function ground(cam, u, v) {
    const ray = add(add(cam.f, cam.r, (u - cam.cx) / cam.fpx), cam.d, (v - cam.cy) / cam.fpx);
    if (ray[2] >= -1e-9) return null;
    const t = cam.C[2] / -ray[2];
    return [cam.C[0] + t * ray[0], cam.C[1] + t * ray[1]];
  }
  // 화면에 보이는 바닥 범위(화면 가운데 세로줄 기준)와 수평선 위치
  function visible(cam) {
    const hd = [cam.f[0], cam.f[1], 0], hz = dot(hd, cam.f);          // 수평 방향의 무한히 먼 점
    const horizon = hz > 1e-9 ? cam.cy + cam.fpx * dot(hd, cam.d) / hz : -Infinity;
    const rowB = cam.h * 0.98, rowT = Math.max(cam.h * 0.25, horizon + cam.h * 0.08);
    const bottom = ground(cam, cam.cx, rowB), top = rowT < rowB ? ground(cam, cam.cx, rowT) : null;
    const L = ground(cam, 0, rowB), R = ground(cam, cam.w, rowB);
    return { near: bottom && bottom[1], far: top && top[1], horizon,
             widthNear: L && R ? Math.hypot(R[0] - L[0], R[1] - L[1]) : null };
  }
  // 설치값 + 사각형(오프셋·시작거리·폭·길이) → 보정점 4개 (① 가까운 왼쪽 ② 가까운 오른쪽 ③ 먼 오른쪽 ④ 먼 왼쪽)
  function rectPoints(p, w, h, W, L, round = true) {
    const cam = camera(p, w, h), x0 = (p.offset || 0) - W / 2, y0 = p.start;
    const pts = [[x0, y0], [x0 + W, y0], [x0 + W, y0 + L], [x0, y0 + L]].map(([X, Y]) => project(cam, X, Y));
    if (pts.some(q => !q)) return null;
    return round ? pts.map(q => [Math.round(q[0] * 10) / 10, Math.round(q[1] * 10) / 10]) : pts;
  }

  // 보정점 4개 + 폭·길이 → 설치값 추정 (수동 보정에서 카메라 값 역산)
  function estimate(pts, W, L, w, h) {
    const Hm = homography8([[0, 0], [W, 0], [W, L], [0, L]], pts);  // 사각형 m → 픽셀 (3x3)
    if (!Hm) return null;
    const cx = w / 2, cy = h / 2, col = j => [Hm[0][j] - cx * Hm[2][j], Hm[1][j] - cy * Hm[2][j], Hm[2][j]];
    const a = col(0), b = col(1), c = col(2);
    // m = (g1/f, g2/f, g3) 의 두 열이 직교·같은 길이 → u = 1/f² 최소제곱
    const e = [[a[0] * b[0] + a[1] * b[1], a[2] * b[2]],
               [a[0] ** 2 + a[1] ** 2 - b[0] ** 2 - b[1] ** 2, a[2] ** 2 - b[2] ** 2]];
    const u = -(e[0][0] * e[0][1] + e[1][0] * e[1][1]) / (e[0][0] ** 2 + e[1][0] ** 2);
    if (!(u > 0)) return null;
    const fpx = 1 / Math.sqrt(u), m = v => [v[0] / fpx, v[1] / fpx, v[2]];
    let m1 = m(a), m2 = m(b), m3 = m(c), lam = 2 / (norm(m1) + norm(m2));
    if (m3[2] * lam < 0) lam = -lam;                      // 사각형이 카메라 앞에 있도록
    let c1 = m1.map(v => v * lam), c2 = m2.map(v => v * lam);
    const t = m3.map(v => v * lam);
    {  // 두 열을 정확히 직교 단위벡터로 (대칭 그람-슈미트)
      const k = dot(c1, c2) / 2, a1 = add(c1, c2, -k), a2 = add(c2, c1, -k);
      c1 = a1.map(v => v / norm(a1)); c2 = a2.map(v => v / norm(a2));
    }
    const c3 = cross(c1, c2);
    // R 의 행 = 카메라 오른쪽 r, 아래 d, 보는 방향 f (사각형 좌표계 기준)
    const R = [[c1[0], c2[0], c3[0]], [c1[1], c2[1], c3[1]], [c1[2], c2[2], c3[2]]];
    const C = [0, 1, 2].map(i => -(R[0][i] * t[0] + R[1][i] * t[1] + R[2][i] * t[2]));  // -Rᵀt
    const f = R[2], r = R[0];
    const tilt = deg(Math.asin(-f[2])), pan = deg(Math.atan2(f[0], f[1]));
    const r0 = [Math.cos(rad(pan)), -Math.sin(rad(pan)), 0], d0 = cross(f, r0);
    const roll = deg(Math.atan2(dot(r, d0), dot(r, r0)));
    const init = { height: C[2], tilt, hfov: deg(2 * Math.atan((w / 2) / fpx)), pan, roll,
                   offset: W / 2 - C[0], start: -C[1] };
    return refine(init, pts, W, L, w, h);
  }

  // 점 4개의 픽셀 오차가 가장 작아지도록 설치값 7개를 다듬음 (Nelder-Mead)
  const KEYS = ["height", "tilt", "hfov", "pan", "roll", "offset", "start"];
  function reprojError(p, pts, W, L, w, h) {
    const q = rectPoints(p, w, h, W, L, false);
    if (!q || !(p.height > 0) || !(p.hfov > 1 && p.hfov < 170)) return 1e12;
    return Math.sqrt(q.reduce((s, v, i) => s + (v[0] - pts[i][0]) ** 2 + (v[1] - pts[i][1]) ** 2, 0) / 4);
  }
  function refine(init, pts, W, L, w, h) {
    const fn = x => reprojError(Object.fromEntries(KEYS.map((k, i) => [k, x[i]])), pts, W, L, w, h);
    const step = [0.3, 1, 1, 1, 0.5, 0.3, 0.5];
    let S = [KEYS.map(k => init[k])];
    if (!S[0].every(Number.isFinite)) return null;
    for (let i = 0; i < 7; i++) { const x = [...S[0]]; x[i] += step[i]; S.push(x); }
    let F = S.map(fn);
    for (let it = 0; it < 3000; it++) {
      const o = [...F.keys()].sort((a, b) => F[a] - F[b]); S = o.map(i => S[i]); F = o.map(i => F[i]);
      if (F[7] - F[0] < 1e-6) break;
      const c = S[0].map((_, j) => S.slice(0, 7).reduce((s, x) => s + x[j], 0) / 7);
      const pt = k => c.map((v, j) => v + k * (S[7][j] - v));
      const xr = pt(-1), fr = fn(xr);
      if (fr < F[0]) { const xe = pt(-2), fe = fn(xe); [S[7], F[7]] = fe < fr ? [xe, fe] : [xr, fr]; }
      else if (fr < F[6]) { S[7] = xr; F[7] = fr; }
      else {
        const xc = pt(fr < F[7] ? -0.5 : 0.5), fc = fn(xc);
        if (fc < Math.min(fr, F[7])) { S[7] = xc; F[7] = fc; }
        else for (let i = 1; i < 8; i++) { S[i] = S[i].map((v, j) => S[0][j] + 0.5 * (v - S[0][j])); F[i] = fn(S[i]); }
      }
    }
    const best = Object.fromEntries(KEYS.map((k, i) => [k, S[0][i]]));
    best.error_px = F[0];
    return best;
  }

  function homography8(src, dst) {
    const A = [], bb = [];
    for (let i = 0; i < 4; i++) {
      const [x, y] = src[i], [u, v] = dst[i];
      A.push([x, y, 1, 0, 0, 0, -u * x, -u * y]); bb.push(u);
      A.push([0, 0, 0, x, y, 1, -v * x, -v * y]); bb.push(v);
    }
    for (let c = 0; c < 8; c++) {
      let p = c;
      for (let r = c + 1; r < 8; r++) if (Math.abs(A[r][c]) > Math.abs(A[p][c])) p = r;
      [A[c], A[p]] = [A[p], A[c]]; [bb[c], bb[p]] = [bb[p], bb[c]];
      if (Math.abs(A[c][c]) < 1e-12) return null;
      for (let r = 0; r < 8; r++) if (r !== c) {
        const k = A[r][c] / A[c][c];
        for (let j = c; j < 8; j++) A[r][j] -= k * A[c][j];
        bb[r] -= k * bb[c];
      }
    }
    const x = bb.map((v, i) => v / A[i][i]);
    return [[x[0], x[1], x[2]], [x[3], x[4], x[5]], [x[6], x[7], 1]];
  }

  // 하향 각도 1° 오차가 거리 y 에서 만드는 거리 오차(%)
  function tiltSensitivity(p, y) {
    if (!(y > 0)) return null;
    const ang = Math.atan2(p.height, y);                  // 그 지점을 내려다보는 각도
    return p.height / Math.sin(ang) ** 2 * rad(1) / y * 100;
  }

  return { camera, project, ground, visible, rectPoints, estimate, tiltSensitivity };
})();
