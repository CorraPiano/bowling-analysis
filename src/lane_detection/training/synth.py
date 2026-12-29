"""Procedural renderer of bowling lanes with exact labels.

World: X lateral (m), Y up, Z along the lane, foul line at Z=0. The target lane is at X=0.
Labels (at half the network resolution): lane mask, left border, right border, foul line,
pin line. They are drawn regardless of occlusions.
"""

import cv2
import numpy as np

W, H = 448, 256  # network input
RW, RH = 576, 324  # rendering
OW, OH = W // 2, H // 2  # labels
LANE = 1.054
HALF = LANE / 2
PIN_Z = 18.29
DECK_Z = 19.2
NEAR = 0.3


def rnd(a, b):
    return np.random.uniform(a, b)


def chance(p):
    return np.random.rand() < p


def pick(options):
    return options[np.random.randint(len(options))]


def jitter(colour, amount=18):
    c = np.array(colour, float) + np.random.uniform(-amount, amount, 3) + rnd(-amount, amount)
    return tuple(float(v) for v in np.clip(c, 0, 255))


def any_colour():
    hsv = np.uint8([[[np.random.randint(180), np.random.randint(0, 256), np.random.randint(20, 256)]]])
    return tuple(float(v) for v in cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0])


class Camera:
    def __init__(self):
        while True:
            width = rnd(0.17, 0.52)  # lane width at the foul line / frame width
            foul_y = rnd(0.72, 1.0) * RH
            centre = (0.5 + np.clip(np.random.normal(0, 0.05), -0.13, 0.13)) * RW
            dist = rnd(2.2, 9.0)
            height = rnd(0.9, 2.7)
            yaw = np.radians(np.random.normal(0, 6) if chance(0.8) else rnd(-22, 22))
            pitch = np.radians(rnd(-2, 17))
            roll = np.radians(np.random.normal(0, 0.8))
            x = rnd(-1.0, 1.0) - np.tan(yaw) * dist * rnd(0.3, 1.0)
            self.position = np.array([x, height, -dist])
            cy, sy, cp, sp = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch)
            forward = np.array([sy * cp, -sp, cy * cp])
            right = np.array([cy, 0, -sy])
            down = np.cross(right, forward)
            cr, sr = np.cos(roll), np.sin(roll)
            self.R = np.stack([cr * right + sr * down, -sr * right + cr * down, forward])
            origin = self.R @ (np.array([0, 0, 0]) - self.position)
            if origin[2] < 1:
                continue
            self.f = width * RW * origin[2] / LANE
            if not 0.6 * RW < self.f < 3.2 * RW:
                continue
            self.cx = centre - self.f * origin[0] / origin[2]
            self.cy = foul_y - self.f * origin[1] / origin[2]
            pins = self.project([[0, 0, PIN_Z]])[0]
            if not (0.06 * RH < pins[1] < foul_y - 0.16 * RH and 0.05 * RW < pins[0] < 0.95 * RW):
                continue
            if not -1.2 * RW < self.cx < 2.2 * RW:
                continue
            return

    def camera_points(self, points):
        return (np.asarray(points, float) - self.position) @ self.R.T

    def pixels(self, cam):
        out = cam[:, :2] * (self.f / cam[:, 2:3])
        out[:, 0] += self.cx
        out[:, 1] += self.cy
        return out

    def project(self, points):
        return self.pixels(self.camera_points(points))

    def polygon(self, points):
        """Projection of a 3D polygon, clipped at the near plane; None if behind."""
        cam = self.camera_points(points)
        if cam[:, 2].min() >= NEAR:
            return np.clip(self.pixels(cam), -20000, 20000)
        out = []
        for i in range(len(cam)):
            a, b = cam[i], cam[(i + 1) % len(cam)]
            if a[2] >= NEAR:
                out.append(a)
            if (a[2] >= NEAR) != (b[2] >= NEAR):
                out.append(a + (b - a) * (NEAR - a[2]) / (b[2] - a[2]))
        if len(out) < 3:
            return None
        return np.clip(self.pixels(np.array(out)), -20000, 20000)


def fill(image, camera, points, colour, alpha=1.0):
    poly = camera.polygon(points)
    if poly is None:
        return
    poly = np.int32(np.round(poly * 8))
    if alpha >= 1:
        cv2.fillPoly(image, [poly], colour, cv2.LINE_AA, 3)
        return
    x0, y0 = np.maximum(poly.min(0) // 8 - 1, 0)
    x1, y1 = np.minimum(poly.max(0) // 8 + 2, [image.shape[1], image.shape[0]])
    if x1 <= x0 or y1 <= y0:
        return
    mask = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.fillPoly(mask, [poly - np.int32([x0 * 8, y0 * 8])], int(255 * alpha), cv2.LINE_AA, 3)
    part = image[y0:y1, x0:x1]
    over = np.empty_like(part)
    over[:] = colour
    weight = mask.astype(np.float32) / 255
    part[:] = cv2.blendLinear(over, part, weight, 1 - weight)


def floor_quad(x0, x1, z0, z1, y=0.0):
    return [[x0, y, z0], [x1, y, z0], [x1, y, z1], [x0, y, z1]]


def noise_image(w, h, scale_x, scale_y, amplitude):
    small = np.random.randn(max(int(h / scale_y), 2), max(int(w / scale_x), 2)).astype(np.float32)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR) * amplitude


""" Top-down texture of boards: columns across the lane, rows along it"""


def wood_texture(colour, boards, contrast, w=160, h=512):
    base = np.array(colour, np.float32)
    per_board = np.random.randn(boards).astype(np.float32) * contrast
    column = np.minimum((np.arange(w) * boards) // w, boards - 1)
    tex = base + per_board[column][None, :, None]
    tex = np.repeat(tex, h, 0)
    tex += noise_image(w, h, 3, rnd(40, 200), contrast * 0.8)[..., None]
    tex += noise_image(w, h, rnd(20, 90), rnd(60, 300), contrast * 1.2)[..., None]
    if chance(0.6):  # seams between boards
        seams = (np.arange(boards)[1:] * w) // boards
        tex[:, seams] -= rnd(3, 20)
    return np.clip(tex, 0, 255).astype(np.uint8)


WOODS = [(150, 195, 225), (120, 175, 220), (80, 140, 200), (60, 120, 190), (170, 200, 215),
         (190, 200, 205), (100, 155, 195), (40, 90, 150), (140, 180, 210), (175, 185, 190)]


class Style:
    def __init__(self):
        wood = jitter(pick(WOODS), 25)
        boards = pick([39, 39, 39, 20, 13, 30])
        contrast = rnd(2, 14)
        self.lane = wood_texture(wood, boards, contrast)
        heads = np.clip(np.array(wood) + rnd(-45, 45) + np.random.uniform(-15, 15, 3), 0, 255)
        self.split = rnd(3.5, 6.5) if chance(0.4) else 0
        if self.split:
            self.lane_heads = wood_texture(heads, boards, contrast)
        self.approach = wood_texture(jitter(wood if chance(0.6) else pick(WOODS), 35), boards, rnd(2, 12))
        kind = pick(["silver", "silver", "dark", "dark", "blue", "any"])
        self.gutter = jitter({"silver": (165, 165, 162), "dark": (48, 44, 46), "blue": (170, 100, 45),
                              "any": any_colour()}[kind], 30)
        self.gutter_width = rnd(0.2, 0.26)
        profile = np.random.uniform(-45, 45, np.random.randint(2, 6))
        self.gutter_profile = profile
        self.divider = jitter(pick([(180, 180, 180), (50, 50, 55), (110, 110, 115), wood, (210, 210, 210),
                                    (160, 90, 40), any_colour()]), 20)
        self.narrow = rnd(0.02, 0.12)
        self.wide = rnd(0.15, 0.55) if chance(0.75) else self.narrow
        self.kickback = jitter(pick([(30, 30, 30), (60, 50, 45), (200, 200, 200), any_colour()]), 15)
        self.foul = pick([(20, 20, 20), (40, 40, 45), (200, 200, 200), (30, 30, 150), None])
        self.foul_width = rnd(0.015, 0.07)
        self.light = rnd(0.6, 1.15)


def warp_floor(image, camera, texture, x0, x1, z0, z1):
    """Draw a floor rectangle with a top-down texture."""
    z0_vis = z0
    # keep the rectangle in front of the camera
    for _ in range(60):
        cam = camera.camera_points(floor_quad(x0, x1, z0_vis, z1))
        if (cam[:, 2] > NEAR).all():
            break
        z0_vis += 0.25
    else:
        return
    if z0_vis >= z1:
        return
    dst = np.float32(camera.pixels(cam))
    xa, ya = np.floor(dst.min(0)).astype(int)
    xb, yb = np.ceil(dst.max(0)).astype(int) + 1
    xa, ya, xb, yb = max(xa, 0), max(ya, 0), min(xb, RW), min(yb, RH)
    if xb <= xa or yb <= ya:
        return
    th, tw = texture.shape[:2]
    v0 = th * (z0_vis - z0) / (z1 - z0)
    src = np.float32([[0, v0], [tw, v0], [tw, th], [0, th]])
    H_ = cv2.getPerspectiveTransform(src, dst - np.float32([xa, ya]))
    warped = cv2.warpPerspective(texture, H_, (xb - xa, yb - ya), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    mask = np.zeros((yb - ya, xb - xa), np.uint8)
    cv2.fillConvexPoly(mask, np.int32(np.round((dst - [xa, ya]) * 8)), 255, cv2.LINE_AA, 3)
    m = mask[..., None].astype(np.float32) / 255
    part = image[ya:yb, xa:xb]
    part[:] = (warped * m + part * (1 - m)).astype(np.uint8)


def background(image):
    top, bottom = np.array(any_colour()), np.array(any_colour())
    if chance(0.5):
        top, bottom = top * 0.35, bottom * 0.5
    t = np.linspace(0, 1, RH, dtype=np.float32)[:, None, None]
    image[:] = (top * (1 - t) + bottom * t).astype(np.uint8)
    for _ in range(np.random.randint(5, 60)):
        x, y = rnd(-50, RW), rnd(-50, RH)
        w, h = rnd(3, 180), rnd(3, 120)
        if chance(0.7):
            cv2.rectangle(image, (int(x), int(y)), (int(x + w), int(y + h)), any_colour(), -1)
        elif chance(0.5):
            cv2.ellipse(image, (int(x), int(y)), (int(w / 2), int(h / 2)), rnd(0, 180), 0, 360, any_colour(), -1)
        else:
            cv2.line(image, (int(x), int(y)), (int(x + rnd(-300, 300)), int(y + rnd(-300, 300))), any_colour(),
                     np.random.randint(1, 8))


PIN_SHAPE = [(0.030, 0.0), (0.058, 0.08), (0.060, 0.12), (0.045, 0.19), (0.024, 0.25), (0.032, 0.31),
             (0.030, 0.36), (0.015, 0.381)]


def pin_positions(cx):
    for row in range(4):
        for k in range(row + 1):
            yield cx + (k - row / 2) * 0.305, PIN_Z + row * 0.264


def draw_pins(image, camera, cx, mirror=False, alpha=1.0, keep=1.0):
    colour = jitter((225, 228, 232), 25)
    for x, z in sorted(pin_positions(cx), key=lambda p: -p[1]):
        if not chance(keep):
            continue
        s = -1 if mirror else 1
        outline = [[x - r, s * y, z] for r, y in PIN_SHAPE] + [[x + r, s * y, z] for r, y in PIN_SHAPE[::-1]]
        fill(image, camera, outline, colour, alpha)
        fill(image, camera, [[x - 0.027, s * 0.245, z], [x + 0.027, s * 0.245, z], [x + 0.028, s * 0.27, z],
                             [x - 0.028, s * 0.27, z]], (40, 30, 190), alpha)


def lane_centres(style):
    """Centres of the lanes: pairs share a wide ball return, narrow dividers between pairs."""
    block = LANE + 2 * style.gutter_width
    pair = chance(0.5)
    centres = {0: 0.0}
    gaps = {}
    for direction in (1, -1):
        x = 0.0
        wide = pair if direction == 1 else not pair
        for k in range(1, 5):
            gap = style.wide if wide else style.narrow
            gaps[(direction, k)] = (x + direction * block / 2, x + direction * (block / 2 + gap))
            x += direction * (block + gap)
            centres[direction * k] = x
            wide = not wide
    return centres, gaps


def draw_person(image, camera, x, z):
    """Articulated dark/coloured figure standing at (x, z)."""
    base = camera.camera_points([[x, 0, z]])[0]
    if base[2] < 1.0:
        return
    s = camera.f / base[2]  # pixels per metre
    u, v = camera.pixels(base[None])[0]
    lean = rnd(-0.6, 0.6)

    def p(dx, dy):
        return (int(np.clip(u + (dx + lean * dy * 0.35) * s, -5000, 5000)), int(np.clip(v - dy * s, -5000, 5000)))

    def limb(points, width, colour):
        for a, b in zip(points[:-1], points[1:]):
            cv2.line(image, p(*a), p(*b), colour, max(int(width * s), 1), cv2.LINE_AA)

    pants = jitter(pick([(30, 30, 30), (60, 60, 65), (90, 60, 40), any_colour()]), 15)
    shirt = jitter(pick([(30, 30, 30), (230, 230, 230), any_colour(), any_colour()]), 15)
    skin = jitter((120, 150, 200), 40)
    hip = (rnd(-0.15, 0.15), rnd(0.65, 0.95))
    shoulder = (hip[0] + rnd(-0.35, 0.35), hip[1] + rnd(0.3, 0.6))
    limb([(rnd(-0.7, 0.1), rnd(0, 0.3)), (rnd(-0.35, 0.05), rnd(0.3, 0.55)), hip], rnd(0.12, 0.2), pants)
    limb([(rnd(-0.1, 0.5), rnd(-0.02, 0.05)), (rnd(-0.05, 0.35), rnd(0.35, 0.55)), hip], rnd(0.12, 0.2), pants)
    limb([hip, shoulder], rnd(0.26, 0.45), shirt)
    for side in (-1, 1):
        elbow = (shoulder[0] + side * rnd(0.1, 0.45), shoulder[1] - rnd(-0.2, 0.35))
        limb([shoulder, elbow, (elbow[0] + rnd(-0.3, 0.3), elbow[1] - rnd(-0.25, 0.35))], rnd(0.06, 0.11),
             shirt if chance(0.4) else skin)
    cv2.circle(image, p(shoulder[0] + rnd(-0.08, 0.08), shoulder[1] + 0.27), max(int(0.11 * s), 1), skin, -1, cv2.LINE_AA)


def rounded_blob(image, centre, rx, ry, colour):
    cv2.ellipse(image, (int(centre[0]), int(centre[1])), (int(rx), int(ry)), 0, 0, 360, colour, -1, cv2.LINE_AA)


def render():
    camera = Camera()
    style = Style()
    image = np.zeros((RH, RW, 3), np.uint8)
    background(image)
    centres, gaps = lane_centres(style)
    gw = style.gutter_width

    first, last = -4, 4
    wall_left = first_wall = None
    if chance(0.2):  # the hall ends on one side
        if chance(0.5):
            first = -np.random.randint(0, 3)
            wall_left = centres[first] - HALF - gw - rnd(0.05, 1.0)
        else:
            last = np.random.randint(0, 3)
            first_wall = centres[last] + HALF + gw + rnd(0.05, 1.0)
    indices = [k for k in range(first, last + 1)]

    # floor under everything (approach and carpet)
    edge_l = centres[first] - HALF - gw - 0.3
    edge_r = centres[last] + HALF + gw + 0.3
    under = jitter(pick([style.divider, (60, 60, 60), any_colour()]), 20)
    fill(image, camera, floor_quad(edge_l, edge_r, 0, DECK_Z + 1), under)

    for k in indices:
        cx = centres[k]
        # gutters as parallel stripes of different shade
        n = len(style.gutter_profile)
        for side in (-1, 1):
            inner = cx + side * HALF
            for i, delta in enumerate(style.gutter_profile):
                a, b = inner + side * gw * i / n, inner + side * gw * (i + 1) / n
                colour = tuple(float(v) for v in np.clip(np.array(style.gutter) + delta, 0, 255))
                fill(image, camera, floor_quad(a, b, 0, DECK_Z), colour)
            if chance(0.3):  # thin highlight
                off = inner + side * rnd(0.02, gw - 0.02)
                fill(image, camera, floor_quad(off, off + 0.012, 0, DECK_Z), jitter((210, 210, 210), 40))
        if style.split:
            warp_floor(image, camera, style.lane_heads, cx - HALF, cx + HALF, 0, style.split)
            warp_floor(image, camera, style.lane, cx - HALF, cx + HALF, style.split, DECK_Z)
        else:
            warp_floor(image, camera, style.lane, cx - HALF, cx + HALF, 0, DECK_Z)

    # dividers / ball returns, raised above the floor
    raised = rnd(0, 0.09)
    for (direction, k), (a, b) in gaps.items():
        inside = first <= direction * k <= last and first <= direction * (k - 1) <= last
        if not inside:
            continue
        a, b = sorted((a, b))
        z0 = rnd(-0.3, 0.8)
        if raised > 0.01:
            face = a if camera.position[0] < a else b
            fill(image, camera, [[face, 0, z0], [face, 0, DECK_Z], [face, raised, DECK_Z], [face, raised, z0]],
                 tuple(v * 0.6 for v in style.divider))
        fill(image, camera, floor_quad(a, b, z0, DECK_Z, raised), style.divider)
        if b - a > 0.15:
            for _ in range(np.random.randint(0, 4)):
                x = rnd(a + 0.02, b - 0.02)
                fill(image, camera, floor_quad(x - 0.015, x + 0.015, z0, DECK_Z, raised), jitter(style.divider, 60))
            if chance(0.5):  # end cap of the ball return
                cap = jitter((35, 35, 35), 25)
                fill(image, camera, floor_quad(a, b, z0, z0 + rnd(0.2, 0.9), raised + 0.04), cap)

    # zone markers, arrows, dots, oil and graphics on the wood
    arrow_colour = jitter(pick([(30, 40, 80), (20, 20, 20), (30, 30, 130), (120, 60, 30)]), 20)
    arrow_z = rnd(4.2, 5.0)
    board = LANE / 39
    paint = [(rnd(2, 17), rnd(0.2, 3.0), jitter(any_colour(), 10), rnd(0.06, 0.45))
             for _ in range(np.random.randint(0, 3) if chance(0.3) else 0)]
    for k in indices:
        cx = centres[k]
        if abs(k) <= 2:
            for i in range(-3, 4):
                x, z = cx + i * 5 * board, arrow_z + (3 - abs(i)) * 0.15
                fill(image, camera, [[x - 0.016, 0, z], [x + 0.016, 0, z], [x, 0, z + rnd(0.2, 0.35)]], arrow_colour)
            for i in (-4, -3, -2, -1, 1, 2, 3, 4):
                fill(image, camera, floor_quad(cx + i * 3.5 * board - 0.012, cx + i * 3.5 * board + 0.012, 2.1, 2.17),
                     arrow_colour, 0.8)
        for z, length, colour, alpha in paint:
            fill(image, camera, floor_quad(cx - HALF, cx + HALF, z, z + length), colour, alpha)

    # end of the lanes: pit, kickbacks, masking unit
    for k in indices:
        cx = centres[k]
        pit = jitter((18, 15, 15), 14)
        if chance(0.2):
            pit = jitter(any_colour(), 10)
        top = rnd(0.5, 0.9)
        fill(image, camera, [[cx - HALF - gw, 0, DECK_Z], [cx + HALF + gw, 0, DECK_Z], [cx + HALF + gw, top, DECK_Z],
                             [cx - HALF - gw, top, DECK_Z]], pit)
    kick_z = rnd(16.5, 18.0)
    kick_h = rnd(0.2, 0.7)
    for k in indices:
        for side in (-1, 1):
            x = centres[k] + side * (HALF + gw)
            fill(image, camera, [[x, 0, kick_z], [x, 0, DECK_Z], [x, kick_h, DECK_Z], [x, kick_h, kick_z]], style.kickback)
    mask_z = rnd(17.8, 19.2)
    low, high = rnd(0.45, 0.9), rnd(1.2, 3.0)
    art = chance(0.7)
    base = any_colour()
    for k in indices:
        cx = centres[k]
        w = HALF + gw + style.wide / 2
        fill(image, camera, [[cx - w, low, mask_z], [cx + w, low, mask_z], [cx + w, high, mask_z], [cx - w, high, mask_z]],
             jitter(base, 30))
        if art and abs(k) <= 4:
            for _ in range(np.random.randint(2, 9)):
                x, y = cx + rnd(-w, w), rnd(low, high)
                dx, dy = rnd(0.05, 0.6), rnd(0.05, 0.4)
                fill(image, camera, [[x - dx, y, mask_z], [x, y - dy / 2, mask_z], [x + dx, y, mask_z], [x, y + dy, mask_z]],
                     any_colour())

    # pins and their reflections
    gloss = rnd(0, 0.55)
    keep = 1.0 if chance(0.8) else rnd(0.2, 0.9)
    for k in indices:
        if abs(k) <= 3:
            draw_pins(image, camera, centres[k], mirror=True, alpha=gloss, keep=keep)
            draw_pins(image, camera, centres[k], keep=keep)

    # walls at the side of the hall
    for x in (wall_left, first_wall):
        if x is None:
            continue
        colour = jitter(any_colour(), 10)
        fill(image, camera, [[x, 0, -8], [x, 0, DECK_Z], [x, 3.5, DECK_Z], [x, 3.5, -8]], colour)
        for _ in range(np.random.randint(0, 6)):
            y = rnd(0, 2.5)
            fill(image, camera, [[x, y, -8], [x, y, DECK_Z], [x, y + rnd(0.02, 0.6), DECK_Z], [x, y + rnd(0.02, 0.6), -8]],
                 jitter(colour, 60))

    # reflections on the glossy wood: mirror image of the far end, streaks and lights
    horizon_row = int(camera.project([[0, 0, DECK_Z]])[0][1])
    lanes_mask = np.zeros((RH, RW), np.uint8)
    for k in indices:
        poly = camera.polygon(floor_quad(centres[k] - HALF, centres[k] + HALF, 0.0, PIN_Z - 0.6))
        if poly is not None:
            cv2.fillPoly(lanes_mask, [np.int32(poly)], 255)
    if 10 < horizon_row < RH - 10 and chance(0.6):
        length = min(horizon_row, RH - horizon_row)
        flipped = image[horizon_row - length : horizon_row][::-1]
        flipped = cv2.GaussianBlur(flipped, (0, 0), rnd(1, 5))
        fade = np.linspace(rnd(0.1, 0.55), 0, length, dtype=np.float32)[:, None] ** rnd(0.7, 1.5)
        m = fade[..., None] * (lanes_mask[horizon_row : horizon_row + length, :, None] / 255.0)
        part = image[horizon_row : horizon_row + length]
        part[:] = (part * (1 - m) + flipped * m).astype(np.uint8)
    if chance(0.7):
        glare = np.zeros((RH // 4, RW // 4), np.float32)
        for _ in range(np.random.randint(1, 10)):
            x = int(rnd(0, RW / 4))
            y = int(rnd(max(horizon_row, 0) / 4, RH / 4))
            cv2.ellipse(glare, (x, y), (int(rnd(1, 8)), int(rnd(3, 50))), rnd(-20, 20), 0, 360, rnd(20, 130), -1)
        glare = cv2.resize(cv2.GaussianBlur(glare, (0, 0), rnd(0.8, 4)), (RW, RH))
        where = lanes_mask > 0 if chance(0.7) else np.ones_like(lanes_mask, bool)
        image = np.clip(image + (glare * where)[..., None], 0, 255).astype(np.uint8)

    # foul line
    if style.foul is not None:
        fill(image, camera, floor_quad(edge_l + 0.3, edge_r - 0.3, -style.foul_width, 0.0), jitter(style.foul, 15),
             rnd(0.5, 1.0))
    # approach
    warp_floor_wide(image, camera, style, edge_l, edge_r)
    for z in (-1.8, -3.6):
        for i in range(-3, 4):
            x = i * 5 * board
            fill(image, camera, floor_quad(x - 0.015, x + 0.015, z, z + 0.05), arrow_colour, 0.7)

    # balls, people, ball returns, seats
    for _ in range(np.random.randint(0, 3)):
        z = rnd(1, 17)
        x = centres[pick([0, 0, 0, -1, 1])] + rnd(-0.4, 0.4)
        c = camera.camera_points([[x, 0.108, z]])[0]
        if c[2] > 1:
            centre = camera.pixels(c[None])[0]
            r = camera.f * 0.108 / c[2]
            colour = any_colour()
            rounded_blob(image, centre + [0, 2 * r], r, r * 0.9, tuple(v * 0.8 for v in colour)) if chance(0.3) else None
            rounded_blob(image, centre, r, r, colour)

    persons = np.random.choice([0, 1, 1, 1, 2, 3])
    for i in range(persons):
        x = rnd(-1.3, 0.7) if i == 0 else rnd(-4, 4)
        draw_person(image, camera, x, rnd(-2.0, 0.6) if i == 0 or chance(0.7) else rnd(1, 10))
    for _ in range(np.random.choice([0, 0, 1, 1, 2])):
        x = pick([-1, 1]) * rnd(0.4, 1.8)
        z = rnd(-2.5, -0.1)
        c = camera.camera_points([[x, rnd(0.2, 0.6), z]])[0]
        if c[2] > 1.2:
            centre = camera.pixels(c[None])[0]
            s = camera.f / c[2]
            colour = jitter(pick([(30, 30, 30), (120, 120, 125), (50, 60, 90), any_colour()]), 15)
            w, h = rnd(0.2, 0.55) * s, rnd(0.2, 0.55) * s
            x0, y0 = centre[0] - w / 2, centre[1] - h / 2
            if abs(x0) < 1e4 and abs(y0) < 1e4:
                cv2.rectangle(image, (int(x0), int(y0)), (int(x0 + w), int(y0 + h * 2)), colour, -1)
                rounded_blob(image, (centre[0], y0), w / 2, h / 3, jitter(colour, 25))
    return image, camera


def warp_floor_wide(image, camera, style, edge_l, edge_r):
    width = LANE * 2
    x = -np.ceil((-edge_l) / width) * width
    while x < edge_r:
        a, b = max(x, edge_l), min(x + width, edge_r)
        if b - a > 0.05:
            warp_floor(image, camera, style.approach, a, b, -6.0, -style.foul_width if style.foul is not None else 0.0)
        x += width


def photometric(image):
    img = image.astype(np.float32)
    img *= np.random.uniform(0.6, 1.35) * np.random.uniform(0.85, 1.15, 3).astype(np.float32)
    if chance(0.6):
        img = (img - img.mean()) * rnd(0.6, 1.4) + img.mean()
    if chance(0.5):  # smooth uneven lighting
        img *= (1 + noise_image(W, H, rnd(60, 200), rnd(60, 200), rnd(0.05, 0.25)))[..., None]
    img = np.clip(img, 0, 255)
    if chance(0.5):
        img = 255 * (img / 255) ** rnd(0.6, 1.6)
    if chance(0.3):
        grey = img.mean(axis=2, keepdims=True)
        img = grey + (img - grey) * rnd(0.0, 1.0)
    if chance(0.5):
        img += np.random.randn(H, W, 1).astype(np.float32) * rnd(1, 8)
    img = np.clip(img, 0, 255).astype(np.uint8)
    if chance(0.6):
        img = cv2.GaussianBlur(img, (0, 0), rnd(0.3, 1.6))
    if chance(0.5):
        ok, data = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(rnd(30, 90))])
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    return img


_GRID = np.stack(np.meshgrid(np.arange(OW) + 0.5, np.arange(OH) + 0.5), 2).astype(np.float32)


def line_heat(a, b, sigma=1.1):
    """Gaussian of the distance to the segment a-b (label pixels)."""
    d = (b - a).astype(np.float32)
    rel = _GRID - a.astype(np.float32)
    t = np.clip((rel @ d) / (d @ d + 1e-9), 0, 1)
    dist2 = ((rel - t[..., None] * d) ** 2).sum(2)
    return np.exp(-dist2 / (2 * sigma**2))


def labels(camera):
    scale = np.array([OW / RW, OH / RH])
    corners = camera.project([[-HALF, 0, 0], [HALF, 0, 0], [HALF, 0, PIN_Z], [-HALF, 0, PIN_Z]]) * scale
    bl, br, tr, tl = corners
    mask = np.zeros((OH, OW), np.uint8)
    cv2.fillConvexPoly(mask, np.int32(np.round(corners * 16)), 255, cv2.LINE_AA, 4)
    maps = [mask.astype(np.float32) / 255, line_heat(bl, tl), line_heat(br, tr), line_heat(bl, br), line_heat(tl, tr)]
    return np.stack(maps), corners


def sample():
    """Network input (H,W,3 BGR uint8), label maps (5,H/2,W/2) float32."""
    image, camera = render()
    image = cv2.resize(image, (W, H), interpolation=cv2.INTER_AREA)
    image = photometric(image)
    target, _ = labels(camera)
    return image, target.astype(np.float32)
