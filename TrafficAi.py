from __future__ import annotations

import argparse
import os
import random
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pygame

# ──────────────────────────────────────────────────────────────────────────────
# YOLO integration – imported lazily so the sim still launches without GPU
# ──────────────────────────────────────────────────────────────────────────────
try:
    from ultralytics import YOLO as _YOLO          # pip install ultralytics
    import torch                                    # noqa: F401
    _YOLO_AVAILABLE = True
except ImportError:
    _YOLO_AVAILABLE = False

# COCO class IDs that count as "vehicles"
YOLO_VEHICLE_CLASSES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}

# How often (in real seconds) to run YOLO on a new frame
YOLO_INTERVAL = 0.10          # 10 fps of vision


# ──────────────────────────────────────────────────────────────────────────────
# Constants – identical to original
# ──────────────────────────────────────────────────────────────────────────────
SCREEN_W = 1120
SCREEN_H = 820
MAP_W    = 820
CENTER   = MAP_W // 2
ROAD_W   = 154
ROAD_MIN = CENTER - ROAD_W // 2
ROAD_MAX = CENTER + ROAD_W // 2
FPS      = 60
SIM_SPEED       = 1.25
DECISION_INTERVAL = 5.0
YELLOW_SECONDS  = 2.2
SPAWN_MIN       = 0.35
SPAWN_MAX       = 1.05
SAFE_GAP        = 18.0
INTERSECTION_CLEAR_RECT = pygame.Rect(ROAD_MIN - 34, ROAD_MIN - 34, ROAD_W + 68, ROAD_W + 68)

DIRECTIONS       = ("right", "down", "left", "up")
DIRECTION_LABELS = {"right": "Est", "down": "Sud", "left": "Ouest", "up": "Nord"}
VECTORS = {"right": (1.0, 0.0), "down": (0.0, 1.0), "left": (-1.0, 0.0), "up": (0.0, -1.0)}

LANE_STARTS = {
    "right": [(-70, CENTER + 28), (-70, CENTER + 58)],
    "left":  [(MAP_W + 70, CENTER - 28), (MAP_W + 70, CENTER - 58)],
    "down":  [(CENTER - 58, -70), (CENTER - 28, -70)],
    "up":    [(CENTER + 28, SCREEN_H + 70), (CENTER + 58, SCREEN_H + 70)],
}

STOP_LINES = {
    "right": ROAD_MIN - 12, "left": ROAD_MAX + 12,
    "down":  ROAD_MIN - 12, "up":   ROAD_MAX + 12,
}

QUEUE_ZONES = {
    "right": pygame.Rect(0, CENTER + 4, STOP_LINES["right"], ROAD_MAX - CENTER - 8),
    "left":  pygame.Rect(STOP_LINES["left"], ROAD_MIN + 4, MAP_W - STOP_LINES["left"], CENTER - ROAD_MIN - 8),
    "down":  pygame.Rect(ROAD_MIN + 4, 0, CENTER - ROAD_MIN - 8, STOP_LINES["down"]),
    "up":    pygame.Rect(CENTER + 4, STOP_LINES["up"], ROAD_MAX - CENTER - 8, SCREEN_H - STOP_LINES["up"]),
}

VEHICLE_SPEEDS = {"car": 86.0, "bike": 104.0, "rickshaw": 76.0, "bus": 62.0, "truck": 58.0}
VEHICLE_SIZE   = {"car": (38, 18), "bike": (30, 14), "rickshaw": (34, 22), "bus": (58, 24), "truck": (50, 24)}
VEHICLE_WEIGHTS = [("car", 48), ("bike", 18), ("rickshaw", 15), ("bus", 10), ("truck", 9)]


# ──────────────────────────────────────────────────────────────────────────────
# Vehicle dataclass – unchanged
# ──────────────────────────────────────────────────────────────────────────────
@dataclass
class Vehicle:
    x: float; y: float; direction: str; lane: int
    vehicle_type: str; speed: float
    sprite: Optional[pygame.Surface]
    passed: bool = False; counted: bool = False; waiting_time: float = 0.0

    @property
    def rect(self) -> pygame.Rect:
        w, h = self.sprite.get_size() if self.sprite else vehicle_draw_size(self.vehicle_type, self.direction)
        return pygame.Rect(int(self.x - w / 2), int(self.y - h / 2), w, h)

    @property
    def length(self) -> float:
        r = self.rect
        return float(r.width if self.direction in ("right", "left") else r.height)

    def move(self, distance: float) -> None:
        dx, dy = VECTORS[self.direction]
        self.x += dx * distance; self.y += dy * distance

    def draw(self, surface: pygame.Surface) -> None:
        rect = self.rect
        if self.sprite:
            surface.blit(self.sprite, rect); return
        colors = {"car": (231, 72, 68), "bike": (88, 117, 255),
                  "rickshaw": (238, 152, 73), "bus": (243, 181, 47), "truck": (70, 150, 174)}
        pygame.draw.rect(surface, colors.get(self.vehicle_type, (231, 72, 68)), rect, border_radius=5)
        pygame.draw.rect(surface, (245, 250, 255), rect.inflate(-rect.width*0.55, -rect.height*0.45), border_radius=3)


def vehicle_draw_size(vehicle_type: str, direction: str) -> Tuple[int, int]:
    w, h = VEHICLE_SIZE.get(vehicle_type, VEHICLE_SIZE["car"])
    return (h, w) if direction in ("up", "down") else (w, h)


# ──────────────────────────────────────────────────────────────────────────────
# YOLO worker – runs in a background thread
# ──────────────────────────────────────────────────────────────────────────────
@dataclass
class YOLODetection:
    """One bounding box returned by YOLO."""
    x1: int; y1: int; x2: int; y2: int
    label: str; conf: float; direction: str   # which queue zone it belongs to


class YOLOWorker:
    """Runs YOLO inference on pygame frames in a background thread."""

    def __init__(self, model_name: str = "yolov8n.pt") -> None:
        self.model: Optional[object] = None
        self.model_name = model_name
        self._lock = threading.Lock()
        self._frame: Optional[np.ndarray] = None
        self._results: List[YOLODetection] = []
        self._counts: Dict[str, int] = {d: 0 for d in DIRECTIONS}
        self._fps: float = 0.0
        self._status: str = "Chargement…"
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self.enabled = _YOLO_AVAILABLE

    # ── public API ────────────────────────────────────────────────────────────
    def start(self) -> None:
        if not self.enabled:
            self._status = "ultralytics non installé"
            return
        self._running = True
        self._thread = threading.Thread(target=self._load_and_run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running = False

    def push_frame(self, frame: np.ndarray) -> None:
        """Main thread calls this to send a new frame for processing."""
        with self._lock:
            self._frame = frame

    @property
    def results(self) -> List[YOLODetection]:
        with self._lock:
            return list(self._results)

    @property
    def counts(self) -> Dict[str, int]:
        with self._lock:
            return dict(self._counts)

    @property
    def status(self) -> str:
        return self._status

    @property
    def fps(self) -> float:
        return self._fps

    # ── background thread ────────────────────────────────────────────────────
    def _load_and_run(self) -> None:
        try:
            self._status = "Téléchargement du modèle…"
            self.model = _YOLO(self.model_name)
            self._status = "Actif"
        except Exception as exc:
            self._status = f"Erreur: {exc}"
            self.enabled = False
            return

        last_t = time.perf_counter()
        while self._running:
            with self._lock:
                frame = self._frame
                self._frame = None

            if frame is None:
                time.sleep(0.005)
                continue

            t0 = time.perf_counter()
            detections, counts = self._infer(frame)
            elapsed = time.perf_counter() - t0

            with self._lock:
                self._results = detections
                self._counts  = counts
            self._fps = 1.0 / max(elapsed, 1e-6)
            last_t = t0

    def _infer(self, frame: np.ndarray) -> Tuple[List[YOLODetection], Dict[str, int]]:
        """Run YOLO on a numpy BGR frame, return detections and per-zone counts."""
        results = self.model(frame, verbose=False, conf=0.30)[0]
        detections: List[YOLODetection] = []
        counts = {d: 0 for d in DIRECTIONS}

        boxes = results.boxes
        if boxes is None:
            return detections, counts

        for box in boxes:
            cls_id = int(box.cls[0])
            if cls_id not in YOLO_VEHICLE_CLASSES:
                continue
            conf = float(box.conf[0])
            x1, y1, x2, y2 = (int(v) for v in box.xyxy[0])
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            label = YOLO_VEHICLE_CLASSES[cls_id]

            # Map centroid to a queue zone
            zone = None
            for direction, rect in QUEUE_ZONES.items():
                if rect.collidepoint(cx, cy):
                    zone = direction
                    break

            if zone is not None:
                counts[zone] += 1
                detections.append(YOLODetection(x1, y1, x2, y2, label, conf, zone))

        return detections, counts


# ──────────────────────────────────────────────────────────────────────────────
# Main simulation class
# ──────────────────────────────────────────────────────────────────────────────
class ModernTrafficSimulation:
    def __init__(self, asset_dir: Path) -> None:
        self.asset_dir = asset_dir
        self.vehicles: List[Vehicle] = []
        self.sprite_cache: Dict[Tuple[str, str], Optional[pygame.Surface]] = {}

        # Traffic-light state
        self.current_green  = "right"
        self.pending_green: Optional[str] = None
        self.yellow_timer   = 0.0
        self.decision_timer = 0.0

        # Timers / stats
        self.spawn_timer    = 0.0
        self.elapsed        = 0.0
        self.total_passed   = 0
        self.passed_by_direction = {d: 0 for d in DIRECTIONS}
        self.average_queue  = 0.0
        self.queue_samples  = 0
        self.waiting_for_clear = False
        self.last_queue_counts = {d: 0 for d in DIRECTIONS}
        self.last_priority  = self.current_green

        # UI flags
        self.paused         = False
        self.show_zones     = True

        # ── YOLO ─────────────────────────────────────────────────────────────
        self.yolo = YOLOWorker("yolov8n.pt")
        self.yolo.start()
        self._yolo_push_timer = 0.0   # real-time accumulator for frame pushes
        # offscreen surface used to render-and-capture for YOLO
        self._capture_surf: Optional[pygame.Surface] = None

    # ── reset ─────────────────────────────────────────────────────────────────
    def reset(self) -> None:
        self.vehicles.clear()
        self.current_green  = "right"
        self.pending_green  = None
        self.yellow_timer   = 0.0
        self.decision_timer = 0.0
        self.spawn_timer    = 0.0
        self.elapsed        = 0.0
        self.total_passed   = 0
        self.passed_by_direction  = {d: 0 for d in DIRECTIONS}
        self.average_queue  = 0.0
        self.queue_samples  = 0
        self.waiting_for_clear = False
        self.last_queue_counts = {d: 0 for d in DIRECTIONS}
        self.last_priority  = self.current_green

    # ── update ────────────────────────────────────────────────────────────────
    def update(self, dt: float) -> None:
        if self.paused:
            return

        # Push a frame to YOLO every YOLO_INTERVAL real seconds
        self._yolo_push_timer += dt
        if self._yolo_push_timer >= YOLO_INTERVAL and self._capture_surf is not None:
            self._yolo_push_timer = 0.0
            frame = pygame.surfarray.array3d(self._capture_surf)
            # surfarray gives (W, H, 3) in RGB; convert to (H, W, 3) BGR for YOLO
            frame = np.transpose(frame, (1, 0, 2))[:, :, ::-1].copy()
            self.yolo.push_frame(frame)

        dt *= SIM_SPEED
        self.elapsed += dt
        self.spawn_timer -= dt
        if self.spawn_timer <= 0.0:
            self.spawn_vehicle()
            self.spawn_timer = random.uniform(SPAWN_MIN, SPAWN_MAX)

        self.decision_timer += dt
        if self.pending_green is not None:
            self.yellow_timer -= dt
            self.waiting_for_clear = (self.yellow_timer <= 0.0 and not self.is_intersection_clear())
            if self.yellow_timer <= 0.0 and self.is_intersection_clear():
                self.current_green  = self.pending_green
                self.pending_green  = None
                self.waiting_for_clear = False
                self.decision_timer = 0.0
        elif self.decision_timer >= DECISION_INTERVAL:
            best = self.choose_green_direction()
            if best != self.current_green:
                self.pending_green = best
                self.yellow_timer  = YELLOW_SECONDS
            else:
                self.decision_timer = 0.0

        self.move_vehicles(dt)
        self.remove_old_vehicles()

        # Game-logic counts are ALWAYS the source of truth for the simulation.
        # YOLO runs in parallel for visual detection overlay only.
        queues = self.count_queues_logic()
        self.last_queue_counts = queues
        self.last_priority     = self.priority_from_counts(queues)
        total_q = sum(queues.values())
        self.queue_samples += 1
        self.average_queue += (total_q - self.average_queue) / self.queue_samples

    # ── spawn / sprite ────────────────────────────────────────────────────────
    def spawn_vehicle(self) -> None:
        direction = random.choice(DIRECTIONS)
        lane      = random.randrange(2)
        vtype     = random.choices([i[0] for i in VEHICLE_WEIGHTS],
                                   weights=[i[1] for i in VEHICLE_WEIGHTS], k=1)[0]
        x, y   = LANE_STARTS[direction][lane]
        sprite = self.load_sprite(direction, vtype)
        vehicle = Vehicle(float(x), float(y), direction, lane, vtype,
                          VEHICLE_SPEEDS[vtype] * random.uniform(0.92, 1.08), sprite)
        for other in self.vehicles:
            if other.direction == direction and other.lane == lane:
                if center_distance(vehicle, other) < vehicle.length + 44:
                    return
        self.vehicles.append(vehicle)

    def load_sprite(self, direction: str, vtype: str) -> Optional[pygame.Surface]:
        key = (direction, vtype)
        if key in self.sprite_cache:
            return self.sprite_cache[key]
        path = self.asset_dir / "images" / direction / f"{vtype}.png"
        img  = None
        if path.exists():
            try:
                img = pygame.image.load(str(path)).convert_alpha()
                img = pygame.transform.smoothscale(img, vehicle_draw_size(vtype, direction))
            except pygame.error:
                img = None
        self.sprite_cache[key] = img
        return img

    # ── vehicle physics ───────────────────────────────────────────────────────
    def move_vehicles(self, dt: float) -> None:
        for vehicle in sorted(self.vehicles, key=progress_value, reverse=True):
            max_dist  = vehicle.speed * dt
            committed = has_committed_to_intersection(vehicle)
            if not vehicle.passed and not committed:
                if self.active_green() != vehicle.direction:
                    max_dist = min(max_dist, max(0.0, distance_to_stop_line(vehicle)))
                elif (distance_to_stop_line(vehicle) <= max_dist
                      and not self.can_enter_intersection(vehicle)):
                    max_dist = min(max_dist, max(0.0, distance_to_stop_line(vehicle)))

            gap = self.distance_to_vehicle_ahead(vehicle)
            if gap is not None:
                max_dist = min(max_dist, max(0.0, gap - SAFE_GAP))

            if max_dist <= 0.2:
                vehicle.waiting_time += dt
            else:
                vehicle.move(max_dist)

            if not vehicle.passed and has_crossed_intersection(vehicle):
                vehicle.passed = True
                if not vehicle.counted:
                    vehicle.counted = True
                    self.total_passed += 1
                    self.passed_by_direction[vehicle.direction] += 1

    def distance_to_vehicle_ahead(self, vehicle: Vehicle) -> Optional[float]:
        best: Optional[float] = None
        for other in self.vehicles:
            if other is vehicle or other.direction != vehicle.direction or other.lane != vehicle.lane:
                continue
            d = clearance_between(vehicle, other)
            if d is not None and (best is None or d < best):
                best = d
        return best

    def is_intersection_clear(self) -> bool:
        return all(not (has_committed_to_intersection(v) and v.rect.colliderect(INTERSECTION_CLEAR_RECT))
                   for v in self.vehicles)

    def can_enter_intersection(self, vehicle: Vehicle) -> bool:
        for other in self.vehicles:
            if other is vehicle or other.direction == vehicle.direction:
                continue
            if has_committed_to_intersection(other) and other.rect.colliderect(INTERSECTION_CLEAR_RECT):
                return False
        return True

    def remove_old_vehicles(self) -> None:
        m = 120
        self.vehicles = [v for v in self.vehicles
                         if -m < v.x < MAP_W + m and -m < v.y < SCREEN_H + m]

    def active_green(self) -> Optional[str]:
        return None if self.pending_green else self.current_green

    # ── queue counting ────────────────────────────────────────────────────────
    def count_queues_logic(self) -> Dict[str, int]:
        """Original game-logic counting (fallback when YOLO unavailable)."""
        counts = {d: 0 for d in DIRECTIONS}
        for v in self.vehicles:
            if v.passed or has_committed_to_intersection(v):
                continue
            if QUEUE_ZONES[v.direction].colliderect(v.rect):
                counts[v.direction] += 1
        return counts

    def choose_green_direction(self) -> str:
        # Always decide based on game-logic counts (YOLO is visual overlay only)
        queues = self.count_queues_logic()
        return self.priority_from_counts(queues)

    def priority_from_counts(self, queues: Dict[str, int]) -> str:
        if max(queues.values()) == 0:
            approaching = {d: 0 for d in DIRECTIONS}
            for v in self.vehicles:
                if not v.passed:
                    approaching[v.direction] += 1
            queues = approaching
        return max(DIRECTIONS, key=lambda d: (queues[d],
                                              1 if d == self.current_green else 0,
                                              -DIRECTIONS.index(d)))

    # ── draw ──────────────────────────────────────────────────────────────────
    def draw(self, screen: pygame.Surface, fonts: Dict[str, pygame.font.Font]) -> None:
        # Render map on the capture surface first (so YOLO sees vehicles)
        if self._capture_surf is None:
            self._capture_surf = pygame.Surface((MAP_W, SCREEN_H))
        draw_world_background(self._capture_surf)
        draw_intersection(self._capture_surf)
        for v in self.vehicles:
            v.draw(self._capture_surf)

        # Blit capture surface to screen
        screen.blit(self._capture_surf, (0, 0))

        # Logic counts drive all simulation visuals (zones, dashboard, AI frame)
        logic_queues = self.count_queues_logic()

        # Overlays on screen only
        if self.show_zones:
            draw_queue_zones(screen, logic_queues, self.active_green(), self.elapsed)

        # YOLO bounding boxes are purely visual – drawn on top independently
        draw_yolo_detections(screen, self.yolo.results)

        draw_ai_counter_frame(screen, fonts, self, logic_queues)
        visual_green = self.current_green if self.pending_green is not None else self.active_green()
        draw_lights(screen, visual_green, self.pending_green)
        draw_dashboard(screen, fonts, self, logic_queues)


# ──────────────────────────────────────────────────────────────────────────────
# Helper geometry functions – unchanged from original
# ──────────────────────────────────────────────────────────────────────────────
def center_distance(a: Vehicle, b: Vehicle) -> float:
    return abs(a.x - b.x) if a.direction in ("right", "left") else abs(a.y - b.y)

def progress_value(v: Vehicle) -> float:
    if v.direction == "right":  return v.x
    if v.direction == "left":   return MAP_W - v.x
    if v.direction == "down":   return v.y
    return SCREEN_H - v.y

def vehicle_front(v: Vehicle) -> float:
    r = v.rect
    if v.direction == "right": return v.x + r.width / 2
    if v.direction == "left":  return v.x - r.width / 2
    if v.direction == "down":  return v.y + r.height / 2
    return v.y - r.height / 2

def distance_to_stop_line(v: Vehicle) -> float:
    front = vehicle_front(v)
    stop  = STOP_LINES[v.direction]
    return stop - front if v.direction in ("right", "down") else front - stop

def has_committed_to_intersection(v: Vehicle) -> bool:
    return distance_to_stop_line(v) < -2.0

def clearance_between(v: Vehicle, o: Vehicle) -> Optional[float]:
    vr, or_ = v.rect, o.rect
    if v.direction == "right"  and o.x > v.x: return or_.left  - vr.right
    if v.direction == "left"   and o.x < v.x: return vr.left   - or_.right
    if v.direction == "down"   and o.y > v.y: return or_.top   - vr.bottom
    if v.direction == "up"     and o.y < v.y: return vr.top    - or_.bottom
    return None

def has_crossed_intersection(v: Vehicle) -> bool:
    if v.direction == "right": return v.x > ROAD_MAX
    if v.direction == "left":  return v.x < ROAD_MIN
    if v.direction == "down":  return v.y > ROAD_MAX
    return v.y < ROAD_MIN


# ──────────────────────────────────────────────────────────────────────────────
# Drawing helpers – all unchanged from original
# ──────────────────────────────────────────────────────────────────────────────
def draw_world_background(screen: pygame.Surface) -> None:
    screen.fill((14, 18, 24))
    pygame.draw.rect(screen, (29, 42, 43), pygame.Rect(0, 0, MAP_W, SCREEN_H))
    block_colors = [(45, 78, 62), (39, 68, 80), (51, 66, 54), (45, 55, 72)]
    blocks = [
        pygame.Rect(20, 20, ROAD_MIN - 38, ROAD_MIN - 38),
        pygame.Rect(ROAD_MAX + 18, 20, ROAD_MIN - 38, ROAD_MIN - 38),
        pygame.Rect(20, ROAD_MAX + 18, ROAD_MIN - 38, SCREEN_H - ROAD_MAX - 38),
        pygame.Rect(ROAD_MAX + 18, ROAD_MAX + 18, ROAD_MIN - 38, SCREEN_H - ROAD_MAX - 38),
    ]
    for i, block in enumerate(blocks):
        pygame.draw.rect(screen, block_colors[i], block, border_radius=14)
        for j in range(0, block.width, 52):
            pygame.draw.circle(screen, (61, 98, 70), (block.x + j + 26, block.y + 30), 10)

def draw_intersection(screen: pygame.Surface) -> None:
    road, road_edge = (38, 45, 48), (102, 116, 118)
    line, yellow   = (222, 227, 220), (235, 186, 52)
    pygame.draw.rect(screen, road, (0, ROAD_MIN, MAP_W, ROAD_W))
    pygame.draw.rect(screen, road, (ROAD_MIN, 0, ROAD_W, SCREEN_H))
    pygame.draw.rect(screen, (46, 54, 57), (ROAD_MIN, ROAD_MIN, ROAD_W, ROAD_W))
    for p in [(0,ROAD_MIN,MAP_W,ROAD_MIN),(0,ROAD_MAX,MAP_W,ROAD_MAX)]:
        pygame.draw.line(screen, road_edge, (p[0],p[1]), (p[2],p[3]), 2)
    for p in [(ROAD_MIN,0,ROAD_MIN,SCREEN_H),(ROAD_MAX,0,ROAD_MAX,SCREEN_H)]:
        pygame.draw.line(screen, road_edge, (p[0],p[1]), (p[2],p[3]), 2)
    dashed_line(screen, line, (0,CENTER),(ROAD_MIN-20,CENTER),28,3)
    dashed_line(screen, line, (ROAD_MAX+20,CENTER),(MAP_W,CENTER),28,3)
    dashed_line(screen, line, (CENTER,0),(CENTER,ROAD_MIN-20),28,3)
    dashed_line(screen, line, (CENTER,ROAD_MAX+20),(CENTER,SCREEN_H),28,3)
    pygame.draw.line(screen, yellow, (0,CENTER+2),(ROAD_MIN-18,CENTER+2),2)
    pygame.draw.line(screen, yellow, (ROAD_MAX+18,CENTER+2),(MAP_W,CENTER+2),2)
    pygame.draw.line(screen, yellow, (CENTER+2,0),(CENTER+2,ROAD_MIN-18),2)
    pygame.draw.line(screen, yellow, (CENTER+2,ROAD_MAX+18),(CENTER+2,SCREEN_H),2)
    pygame.draw.line(screen, line, (ROAD_MIN,STOP_LINES["down"]),(ROAD_MAX,STOP_LINES["down"]),4)
    pygame.draw.line(screen, line, (ROAD_MIN,STOP_LINES["up"]),(ROAD_MAX,STOP_LINES["up"]),4)
    pygame.draw.line(screen, line, (STOP_LINES["right"],ROAD_MIN),(STOP_LINES["right"],ROAD_MAX),4)
    pygame.draw.line(screen, line, (STOP_LINES["left"],ROAD_MIN),(STOP_LINES["left"],ROAD_MAX),4)
    draw_crosswalk(screen, ROAD_MIN, ROAD_MIN-34, horizontal=True)
    draw_crosswalk(screen, ROAD_MIN, ROAD_MAX+12, horizontal=True)
    draw_crosswalk(screen, ROAD_MIN-34, ROAD_MIN, horizontal=False)
    draw_crosswalk(screen, ROAD_MAX+12, ROAD_MIN, horizontal=False)

def dashed_line(screen, color, start, end, dash, width):
    x1,y1=start; x2,y2=end
    h = y1==y2
    length = abs(x2-x1) if h else abs(y2-y1)
    sign   = 1 if ((x2-x1) if h else (y2-y1))>=0 else -1
    pos    = 0
    while pos < length:
        if (pos//dash)%2==0:
            ep = min(pos+dash//2, length)
            if h: pygame.draw.line(screen,color,(x1+sign*pos,y1),(x1+sign*ep,y1),width)
            else: pygame.draw.line(screen,color,(x1,y1+sign*pos),(x1,y1+sign*ep),width)
        pos += dash

def draw_crosswalk(screen, x, y, horizontal):
    color = (224, 230, 222)
    for i in range(10):
        if horizontal: pygame.draw.rect(screen, color, (x+i*15, y, 8, 22), border_radius=2)
        else:          pygame.draw.rect(screen, color, (x, y+i*15, 22, 8), border_radius=2)

def draw_queue_zones(screen, counts, active_green, elapsed):
    overlay = pygame.Surface((MAP_W, SCREEN_H), pygame.SRCALPHA)
    for direction, rect in QUEUE_ZONES.items():
        is_active = direction == active_green
        color  = (56, 220, 120, 50)  if is_active else (255, 82, 82, 44)
        border = (56, 220, 120, 150) if is_active else (255, 82, 82, 130)
        pygame.draw.rect(overlay, color, rect, border_radius=8)
        pygame.draw.rect(overlay, border, rect, 2, border_radius=8)
        draw_scan_sweep(overlay, rect, direction, elapsed, is_active)
        draw_camera_badge(overlay, rect, direction, is_active)
        draw_zone_label(overlay, rect, str(counts[direction]), is_active)
    screen.blit(overlay, (0, 0))

def draw_scan_sweep(surface, rect, direction, elapsed, active):
    color = (82,255,150,140) if active else (255,105,105,120)
    phase = (elapsed*0.9)%1.0
    if direction in ("right","left"):
        x = rect.left + int(rect.width*phase)
        pygame.draw.line(surface, color, (x,rect.top+6),(x,rect.bottom-6),3)
    else:
        y = rect.top + int(rect.height*phase)
        pygame.draw.line(surface, color, (rect.left+6,y),(rect.right-6,y),3)

def draw_camera_badge(surface, rect, direction, active):
    color = (76,238,136,190) if active else (255,118,118,170)
    if direction=="right":   pos=(rect.left+12,rect.top+12)
    elif direction=="left":  pos=(rect.right-28,rect.bottom-28)
    elif direction=="down":  pos=(rect.right-28,rect.top+12)
    else:                    pos=(rect.left+12,rect.bottom-28)
    camera=pygame.Rect(pos[0],pos[1],16,16)
    pygame.draw.rect(surface,(14,18,24,210),camera,border_radius=5)
    pygame.draw.circle(surface,color,camera.center,4)
    pygame.draw.circle(surface,(235,244,248,120),camera.center,8,1)

def draw_zone_label(surface, rect, text, active):
    font  = pygame.font.SysFont("consolas", 18, bold=True)
    color = (214,255,229) if active else (255,221,221)
    badge = pygame.Rect(rect.centerx-18, rect.centery-15, 36, 30)
    pygame.draw.rect(surface,(16,20,24,190),badge,border_radius=10)
    rendered = font.render(text,True,color)
    surface.blit(rendered, rendered.get_rect(center=badge.center))


# ──────────────────────────────────────────────────────────────────────────────
# NEW: Draw YOLO bounding boxes on screen
# ──────────────────────────────────────────────────────────────────────────────
def draw_yolo_detections(screen: pygame.Surface, detections: List[YOLODetection]) -> None:
    """Draw green bounding boxes and labels for every YOLO detection."""
    if not detections:
        return
    overlay = pygame.Surface((MAP_W, SCREEN_H), pygame.SRCALPHA)
    font    = pygame.font.SysFont("consolas", 11, bold=True)

    zone_colors = {
        "right": (56, 220, 120, 200),
        "left":  (84, 180, 255, 200),
        "down":  (255, 180, 50,  200),
        "up":    (220, 80,  220, 200),
    }

    for det in detections:
        color = zone_colors.get(det.direction, (200, 200, 200, 200))
        box   = pygame.Rect(det.x1, det.y1, det.x2 - det.x1, det.y2 - det.y1)

        # Filled semi-transparent box
        inner = pygame.Surface((box.width, box.height), pygame.SRCALPHA)
        inner.fill((*color[:3], 30))
        overlay.blit(inner, box.topleft)

        # Border
        pygame.draw.rect(overlay, color, box, 2, border_radius=4)

        # Corner ticks (like a targeting reticle)
        tick = 6
        for cx, cy, dx, dy in [
            (box.left,  box.top,    1,  1),
            (box.right, box.top,   -1,  1),
            (box.left,  box.bottom, 1, -1),
            (box.right, box.bottom,-1, -1),
        ]:
            pygame.draw.line(overlay, color, (cx, cy), (cx + dx*tick, cy), 2)
            pygame.draw.line(overlay, color, (cx, cy), (cx, cy + dy*tick), 2)

        # Label badge
        label = f"{det.label} {det.conf:.0%}"
        txt   = font.render(label, True, (240, 248, 255))
        badge = pygame.Rect(box.left, box.top - 18, txt.get_width() + 8, 16)
        if badge.top < 0:
            badge.top = box.bottom + 2
        pygame.draw.rect(overlay, (*color[:3], 200), badge, border_radius=4)
        overlay.blit(txt, (badge.left + 4, badge.top + 1))

    screen.blit(overlay, (0, 0))


# ──────────────────────────────────────────────────────────────────────────────
# Dashboard helpers – mostly unchanged, with YOLO status added
# ──────────────────────────────────────────────────────────────────────────────
def draw_lights(screen, active_green, pending_green):
    positions = {
        "right": (ROAD_MIN-58, CENTER+102), "down":  (CENTER-102, ROAD_MIN-58),
        "left":  (ROAD_MAX+58, CENTER-102), "up":    (CENTER+102, ROAD_MAX+58),
    }
    for direction, pos in positions.items():
        if pending_green is not None:
            state = "yellow" if direction == active_green else "red"
        else:
            state = "green" if direction == active_green else "red"
        draw_signal(screen, pos, state, direction)

def draw_signal(screen, center, state, direction):
    x, y = center
    box  = pygame.Rect(x-16, y-33, 32, 66)
    accent = {"red":(247,61,70),"yellow":(247,197,66),"green":(52,224,108)}[state]
    label_font = pygame.font.SysFont("segoeui",12,bold=True)
    label      = label_font.render(DIRECTION_LABELS[direction].upper(),True,(236,242,248))
    label_rect = pygame.Rect(0,0,label.get_width()+16,22)
    if direction=="right":   label_rect.midright=(box.left-8,box.centery)
    elif direction=="left":  label_rect.midleft=(box.right+8,box.centery)
    elif direction=="down":  label_rect.midbottom=(box.centerx,box.top-8)
    else:                    label_rect.midtop=(box.centerx,box.bottom+8)
    pygame.draw.rect(screen,(17,21,24),label_rect,border_radius=9)
    pygame.draw.rect(screen,accent,label_rect,1,border_radius=9)
    screen.blit(label,label.get_rect(center=label_rect.center))
    pygame.draw.rect(screen,(17,21,24),box,border_radius=13)
    pygame.draw.rect(screen,accent,box,2,border_radius=13)
    colors = {"red":((247,61,70),(65,68,67),(65,68,67)),
              "yellow":((65,68,67),(247,197,66),(65,68,67)),
              "green":((65,68,67),(65,68,67),(52,224,108))}[state]
    for i,color in enumerate(colors):
        pygame.draw.circle(screen,color,(x,y-20+i*20),7)
        if color!=(65,68,67):
            glow=pygame.Surface((34,34),pygame.SRCALPHA)
            pygame.draw.circle(glow,color+(55,),(17,17),16)
            screen.blit(glow,(x-17,y-37+i*20))
    draw_signal_arrow(screen,center,direction,accent)

def draw_signal_arrow(screen,center,direction,color):
    x,y=center
    if direction=="right":
        pts=[(x+26,y-8),(x+46,y),(x+26,y+8)]; ls,le=(x+20,y),(x+42,y)
    elif direction=="left":
        pts=[(x-26,y-8),(x-46,y),(x-26,y+8)]; ls,le=(x-20,y),(x-42,y)
    elif direction=="down":
        pts=[(x-8,y+26),(x,y+46),(x+8,y+26)]; ls,le=(x,y+20),(x,y+42)
    else:
        pts=[(x-8,y-26),(x,y-46),(x+8,y-26)]; ls,le=(x,y-20),(x,y-42)
    pygame.draw.line(screen,color,ls,le,5)
    pygame.draw.polygon(screen,color,pts)


def draw_ai_counter_frame(screen, fonts, sim, queues):
    priority = sim.priority_from_counts(queues)
    active   = sim.active_green()
    total    = sum(queues.values())
    frame    = pygame.Rect(24, 24, 270, 180)
    fs       = pygame.Surface(frame.size, pygame.SRCALPHA)
    fs.fill((10,15,20,206))
    pygame.draw.rect(fs,(38,48,60),fs.get_rect(),1,border_radius=16)

    pulse       = 0.5 + 0.5*abs(((sim.elapsed*1.7)%2.0)-1.0)
    pulse_color = (76,238,136,int(90+pulse*110))
    pygame.draw.rect(fs,pulse_color,fs.get_rect().inflate(-2,-2),2,border_radius=16)

    # Title + status badge
    yolo_ok    = sim.yolo.enabled and sim.yolo.status == "Actif"
    badge_text = "YOLO ACTIF" if yolo_ok else ("SCAN LOGIQUE" if not sim.yolo.enabled else sim.yolo.status[:12])
    badge_col  = (76,238,136) if yolo_ok else (247,197,66)
    fs.blit(fonts["medium"].render("Compteur IA",True,(245,248,252)),(18,14))
    sb = pygame.Rect(154,18,100,22)
    pygame.draw.rect(fs,(20,27,35),sb,border_radius=9)
    st = fonts["tiny_bold"].render(badge_text,True,badge_col)
    fs.blit(st,st.get_rect(center=sb.center))

    decision = f"Priorite: {DIRECTION_LABELS[priority]}" if active else "Centre en liberation"
    fs.blit(fonts["small"].render(decision,True,(216,228,238)),(18,48))
    fs.blit(fonts["tiny"].render(f"Vehicules detectes: {total}",True,(137,151,168)),(18,72))

    # YOLO fps line
    if sim.yolo.enabled:
        fps_txt = f"Vision: {sim.yolo.fps:.1f} fps"
    else:
        fps_txt = "Vision: mode logique"
    fs.blit(fonts["tiny"].render(fps_txt,True,(100,130,160)),(18,88))

    max_count = max(1,max(queues.values()))
    start_y   = 108
    for i,direction in enumerate(DIRECTIONS):
        x = 18+(i%2)*124; y = start_y+(i//2)*34
        draw_counter_chip(fs,fonts,x,y,direction,queues[direction],max_count,direction==priority)
    screen.blit(fs,frame.topleft)

def draw_counter_chip(surface,fonts,x,y,direction,count,max_count,priority):
    chip   = pygame.Rect(x,y,110,26)
    border = (76,238,136) if priority else (55,68,82)
    pygame.draw.rect(surface,(18,25,32),chip,border_radius=9)
    pygame.draw.rect(surface,border,chip,1,border_radius=9)
    surface.blit(fonts["tiny"].render(DIRECTION_LABELS[direction][:5].upper(),True,(196,207,218)),(chip.x+8,chip.y+6))
    bar=pygame.Rect(chip.x+52,chip.y+10,30,6)
    pygame.draw.rect(surface,(42,52,64),bar,border_radius=3)
    fill=max(2 if count>0 else 0,int(bar.width*(count/max_count)))
    if fill:
        col=(76,238,136) if priority else (84,139,245)
        pygame.draw.rect(surface,col,(bar.x,bar.y,fill,bar.height),border_radius=3)
    v=fonts["tiny_bold"].render(str(count),True,(245,248,252))
    surface.blit(v,v.get_rect(midright=(chip.right-8,chip.centery)))

def draw_dashboard(screen, fonts, sim, logic_queues):
    panel=pygame.Rect(MAP_W,0,SCREEN_W-MAP_W,SCREEN_H)
    pygame.draw.rect(screen,(13,17,24),panel)
    pygame.draw.line(screen,(54,64,76),(MAP_W,0),(MAP_W,SCREEN_H),2)

    screen.blit(fonts["title"].render("Traffic AI",True,(245,248,252)),(MAP_W+28,28))
    screen.blit(fonts["small"].render("detection YOLO en temps reel",True,(137,151,168)),(MAP_W+30,66))

    active=sim.active_green()
    active_text  = "Transition jaune" if active is None else f"Vert: {DIRECTION_LABELS[active]}"
    active_color = (247,197,66) if active is None else (64,224,119)
    card=pygame.Rect(MAP_W+24,104,252,92)
    pygame.draw.rect(screen,(23,30,39),card,border_radius=14)
    pygame.draw.rect(screen,(48,60,73),card,1,border_radius=14)
    screen.blit(fonts["small"].render("Decision actuelle",True,(137,151,168)),(card.x+18,card.y+16))
    screen.blit(fonts["medium"].render(active_text,True,active_color),(card.x+18,card.y+42))

    remaining=max(0.0,DECISION_INTERVAL-sim.decision_timer)
    if sim.pending_green: remaining=max(0.0,sim.yellow_timer)
    draw_metric(screen,fonts,MAP_W+24,218,"Prochaine decision",f"{remaining:04.1f}s")
    draw_metric(screen,fonts,MAP_W+154,218,"Vehicules passes",str(sim.total_passed))
    draw_metric(screen,fonts,MAP_W+24,316,"File moyenne",f"{sim.average_queue:04.1f}")
    draw_metric(screen,fonts,MAP_W+154,316,"En circulation",str(len(sim.vehicles)))

    # --- Queue bars: always from game-logic counts (reliable, always accurate) ---
    max_q = max(1, max(logic_queues.values()))
    y = 430
    screen.blit(fonts["small"].render("Comptage par zone (logique jeu)",True,(190,201,213)),(MAP_W+28,y-36))
    for direction in DIRECTIONS:
        draw_queue_bar(screen,fonts,MAP_W+28,y,direction,logic_queues[direction],max_q,direction==active)
        y += 58

    # --- YOLO status + its own counts as secondary info ---
    yolo_status_y = y + 6
    yolo_ok = sim.yolo.enabled and sim.yolo.status == "Actif"
    status_color = (64,224,119) if yolo_ok else (247,197,66)
    screen.blit(fonts["small"].render(f"YOLO: {sim.yolo.status}", True, status_color),(MAP_W+28,yolo_status_y))
    if sim.yolo.enabled:
        yolo_counts = sim.yolo.counts
        yolo_total  = sum(yolo_counts.values())
        detail = f"Modele: yolov8n  |  {sim.yolo.fps:.1f} fps"
        screen.blit(fonts["tiny"].render(detail, True,(100,130,160)),(MAP_W+28,yolo_status_y+20))

    help_lines=["Espace: pause","R: recommencer","Z: zones","Echap: quitter"]
    yh=SCREEN_H-100
    for line in help_lines:
        screen.blit(fonts["small"].render(line,True,(137,151,168)),(MAP_W+30,yh)); yh+=24

def draw_metric(screen,fonts,x,y,label,value):
    card=pygame.Rect(x,y,122,74)
    pygame.draw.rect(screen,(23,30,39),card,border_radius=12)
    pygame.draw.rect(screen,(47,59,73),card,1,border_radius=12)
    screen.blit(fonts["tiny"].render(label,True,(137,151,168)),(x+12,y+12))
    screen.blit(fonts["metric"].render(value,True,(245,248,252)),(x+12,y+34))

def draw_queue_bar(screen,fonts,x,y,direction,value,max_value,active):
    label=fonts["small"].render(DIRECTION_LABELS[direction],True,(230,236,242) if active else (158,171,187))
    screen.blit(label,(x,y))
    track=pygame.Rect(x,y+24,220,14)
    pygame.draw.rect(screen,(34,42,52),track,border_radius=7)
    fw=int(track.width*(value/max_value))
    col=(64,224,119) if active else (84,139,245)
    if fw>0: pygame.draw.rect(screen,col,(track.x,track.y,fw,track.height),border_radius=7)
    screen.blit(fonts["small"].render(str(value),True,(245,248,252)),(x+232,y+18))

def build_fonts():
    return {
        "title":     pygame.font.SysFont("segoeui",34,bold=True),
        "medium":    pygame.font.SysFont("segoeui",22,bold=True),
        "metric":    pygame.font.SysFont("consolas",22,bold=True),
        "small":     pygame.font.SysFont("segoeui",16),
        "tiny":      pygame.font.SysFont("segoeui",12),
        "tiny_bold": pygame.font.SysFont("segoeui",12,bold=True),
    }


# ──────────────────────────────────────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--headless-seconds", type=float, default=0.0)
    p.add_argument("--no-yolo", action="store_true",
                   help="Disable YOLO and use game-logic counting only")
    return p.parse_args()


def main():
    args = parse_args()
    if args.headless_seconds > 0:
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

    pygame.init()
    screen = pygame.display.set_mode((SCREEN_W, SCREEN_H))
    pygame.display.set_caption("Modern Traffic AI – YOLO Vision")
    clock  = pygame.time.Clock()
    fonts  = build_fonts()
    sim    = ModernTrafficSimulation(Path(__file__).resolve().parent)

    if args.no_yolo:
        sim.yolo.enabled = False
        sim.yolo._status = "Désactivé (--no-yolo)"

    running         = True
    headless_elapsed = 0.0

    while running:
        raw_dt = clock.tick(FPS) / 1000.0
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE: running = False
                elif event.key == pygame.K_SPACE: sim.paused = not sim.paused
                elif event.key == pygame.K_r:     sim.reset()
                elif event.key == pygame.K_z:     sim.show_zones = not sim.show_zones

        sim.update(raw_dt)
        sim.draw(screen, fonts)
        pygame.display.flip()

        if args.headless_seconds > 0:
            headless_elapsed += raw_dt
            if headless_elapsed >= args.headless_seconds:
                running = False

    sim.yolo.stop()
    pygame.quit()


if __name__ == "__main__":
    main()
