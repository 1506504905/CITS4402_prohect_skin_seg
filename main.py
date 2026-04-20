import tkinter as tk
from tkinter import filedialog, messagebox, scrolledtext
from PIL import Image, ImageTk

import cv2
import numpy as np
import mediapipe as mp
import os, time, logging
import onnxruntime as ort

from sklearn.cluster import DBSCAN
from sklearn.preprocessing import normalize
from sklearn.metrics.pairwise import cosine_distances

# Make sure local model files are present
_PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
_PROJECT_MODEL_DIR = os.path.join(_PROJECT_ROOT, "models")

_FACE_LANDMARKER_MODEL = os.path.join(_PROJECT_MODEL_DIR, "face_landmarker.task")
_ARCFACE_MODEL_PATH = os.path.join(_PROJECT_MODEL_DIR, "w600k_mbf.onnx")

_missing_models = []

if not os.path.isfile(_FACE_LANDMARKER_MODEL):
    _missing_models.append("face_landmarker.task")
else:
    print(f"FaceLandmarker model ready: {_FACE_LANDMARKER_MODEL}")

if not os.path.isfile(_ARCFACE_MODEL_PATH):
    _missing_models.append("w600k_mbf.onnx")
else:
    print(f"ArcFace model ready: {_ARCFACE_MODEL_PATH}")

if _missing_models:
    _missing_models_text = ", ".join(_missing_models)
    raise FileNotFoundError(
        "Missing required model file(s) in the project models directory "
        f"'{_PROJECT_MODEL_DIR}': {_missing_models_text}. "
        "This application does not auto-download models. "
        "Please add the required file(s) and restart."
    )

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
print(
    "Imports OK  |  ONNX runtime required and ArcFace model ready:",
    os.path.isfile(_ARCFACE_MODEL_PATH),
)


class FaceProcessor:
    """
    Handles the full face-analysis pipeline:
      • Face detection (bounding boxes derived from FaceLandmarker)
      • Landmark extraction: right iris centre, left iris centre, nose tip
      • Affine alignment + crop to 125x125
      • Face embedding (ArcFace via ONNX directly) + DBSCAN identity clustering
    """

    FACE_SZ = 125

    # Target landmark positions in the 125×125 aligned output
    _DST = np.float32(
        [[40, 40], [85, 40], [63, 70]]  # right eye  # left eye
    )  # nose tip

    # Landmark colours: right-eye=Red, left-eye=Green, nose=Blue  (BGR)
    _COLOURS = {
        "right_eye": (0, 0, 255),
        "left_eye": (0, 255, 0),
        "nose_tip": (255, 0, 0),
    }

    def __init__(self):
        BaseOptions = mp.tasks.BaseOptions
        FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
        VisionRunningMode = mp.tasks.vision.RunningMode

        options = FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=_FACE_LANDMARKER_MODEL),
            running_mode=VisionRunningMode.IMAGE,
            num_faces=4,
            min_face_detection_confidence=0.5,
        )
        self._landmarker = mp.tasks.vision.FaceLandmarker.create_from_options(options)

        # Lazy-loaded ONNX inference session for ArcFace
        self._ort_session = None

    # ------------------------------------------------------------------ #
    def _iris(self, lms, start, w, h):
        """Mean of 5 iris landmarks → (x, y) array."""
        return np.mean(
            [[lms[i].x * w, lms[i].y * h] for i in range(start, start + 5)],
            axis=0,
        )

    # ------------------------------------------------------------------ #
    def skin_mask(self, img_bgr):
        """
        Return a binary skin mask using a simple YCrCb threshold.
        White pixels (255) are classified as skin.
        """
        ycrcb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2YCrCb)
        lower = np.array([0, 133, 77], dtype=np.uint8)
        upper = np.array([255, 173, 127], dtype=np.uint8)
        return cv2.inRange(ycrcb, lower, upper)

    # ------------------------------------------------------------------ #
    def skin_ratio(self, img_bgr):
        """Return the fraction of pixels classified as skin."""
        mask = self.skin_mask(img_bgr)
        return float(np.count_nonzero(mask)) / mask.size

    # ------------------------------------------------------------------ #
    def skin_segmented(self, img_bgr):
        """Keep only skin pixels and turn all non-skin regions black."""
        mask = self.skin_mask(img_bgr)
        return cv2.bitwise_and(img_bgr, img_bgr, mask=mask)

    # ------------------------------------------------------------------ #
    def process(self, img_bgr):
        """
        Full single-image pipeline.

        Returns
        -------
        output  : annotated BGR image (bboxes, landmarks, aligned faces in corners)
        aligned : list of 125x125 BGR face crops (without landmark dots)
        info    : list of dicts  {'bbox': (x1,y1,x2,y2), 'landmarks': (re, le, nt)}
        """
        h, w = img_bgr.shape[:2]
        out = img_bgr.copy()
        ycrcb_img_bgr = self.skin_segmented(img_bgr)
        rgb = cv2.cvtColor(ycrcb_img_bgr, cv2.COLOR_BGR2RGB)

        # ── Convert to mp.Image and run FaceLandmarker ────────────────
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        res = self._landmarker.detect(mp_image)

        aligned_faces, face_info = [], []

        if res.face_landmarks:
            for lms in res.face_landmarks:
                # lms is a list of 478 NormalizedLandmark objects directly
                # (no extra .landmark accessor needed, unlike the old API)

                # ── Bounding box (convex hull of 468 base landmarks) ──────
                xs = [lm.x * w for lm in lms[:468]]
                ys = [lm.y * h for lm in lms[:468]]
                x1 = max(0, int(min(xs)))
                y1 = max(0, int(min(ys)))
                x2 = min(w - 1, int(max(xs)))
                y2 = min(h - 1, int(max(ys)))
                cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 0), 2)

                # ── Key landmarks ─────────────────────────────────────────
                re = self._iris(lms, 468, w, h)  # right iris
                le = self._iris(lms, 473, w, h)  # left iris
                nt = np.array([lms[4].x * w, lms[4].y * h])  # nose tip

                # Draw circles on original face
                for pt, key in [(re, "right_eye"), (le, "left_eye"), (nt, "nose_tip")]:
                    cv2.circle(out, tuple(pt.astype(int)), 5, self._COLOURS[key], -1)

                # ── Affine alignment → 125×125 crop ──────────────────────
                src = np.float32([re, le, nt])
                M = cv2.getAffineTransform(src, self._DST)
                aligned = cv2.warpAffine(
                    ycrcb_img_bgr, M, (self.FACE_SZ, self.FACE_SZ)
                )
                mask = self.skin_mask(aligned)
                ratio = self.skin_ratio(aligned)

                aligned_faces.append(aligned)
                face_info.append(
                    {
                        "bbox": (x1, y1, x2, y2),
                        "landmarks": (re, le, nt),
                        "skin_mask": mask,
                        "skin_ratio": ratio,
                    }
                )

        # ── Place aligned faces in image corners ─────────────────────────
        SZ = self.FACE_SZ
        corners = [
            (0, 0),  # top-left
            (w - SZ, 0),  # top-right
            (0, h - SZ),  # bottom-left
            (w - SZ, h - SZ),  # bottom-right
        ]
        for i, face in enumerate(aligned_faces[:4]):
            cx, cy = corners[i]
            # Safety guard for very small images
            if cx >= 0 and cy >= 0 and cx + SZ <= w and cy + SZ <= h:
                out[cy : cy + SZ, cx : cx + SZ] = face
                # Landmark dots at fixed target positions
                for (tx, ty), key in [
                    ((40, 40), "right_eye"),
                    ((85, 40), "left_eye"),
                    ((63, 70), "nose_tip"),
                ]:
                    cv2.circle(out, (cx + tx, cy + ty), 3, self._COLOURS[key], -1)

        return out, aligned_faces, face_info

    # ------------------------------------------------------------------ #
    def _load_ort_session(self):
        """Lazy-load the ArcFace ONNX inference session."""
        if self._ort_session is not None:
            return self._ort_session
        try:
            self._ort_session = ort.InferenceSession(
                _ARCFACE_MODEL_PATH,
                providers=["CPUExecutionProvider"],
            )
            logging.info(f"ArcFace ONNX session loaded: {_ARCFACE_MODEL_PATH}")
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load required ArcFace ONNX model: {_ARCFACE_MODEL_PATH}"
            ) from exc
        return self._ort_session

    # ------------------------------------------------------------------ #
    def get_embedding(self, face_bgr):
        """
        Returns a 1-D numpy embedding vector.

        Uses ArcFace (direct onnxruntime, no insightface wrapper).

        ArcFace preprocessing:
          • Resize to 112×112
          • BGR → RGB, float32, normalise to [-1, 1]  ( (x - 127.5) / 127.5 )
          • Transpose to NCHW  (1, 3, 112, 112)
        """
        sess = self._load_ort_session()
        try:
            face_112 = cv2.resize(face_bgr, (112, 112))
            face_rgb = cv2.cvtColor(face_112, cv2.COLOR_BGR2RGB)
            face_f32 = (face_rgb.astype(np.float32) - 127.5) / 127.5
            face_nchw = np.transpose(face_f32, (2, 0, 1))[
                np.newaxis, :
            ]  # (1,3,112,112)
            input_name = sess.get_inputs()[0].name
            output = sess.run(None, {input_name: face_nchw})[0]  # (1, 512)
            return output[0]
        except Exception as exc:
            raise RuntimeError("ArcFace embedding inference failed.") from exc

    # ------------------------------------------------------------------ #
    def cluster_faces(self, embeddings):
        """
        Cluster face embeddings with DBSCAN (cosine distance).

        eps=0.50 is the midpoint between:
          • 0.40 (too tight — splits same person across poses)
          • 0.65 (too loose — merges everyone into one cluster)
        Adjust via the DBSCAN_EPS constant at the top of this method if needed.

        Returns
        -------
        labels         : int array, one label per embedding (-1 = noise)
        n_identities   : count of unique identity clusters (noise excluded)
        dist_stats     : dict with 'min', 'mean', 'median', 'max' of off-diagonal
                         pairwise distances (useful for tuning eps)
        """
        if not embeddings:
            return np.array([]), 0, {}

        DBSCAN_EPS = 0.50

        arr = normalize(np.array(embeddings))
        dist = cosine_distances(arr)

        # ── Distance diagnostics (off-diagonal pairs only) ────────────
        n = len(embeddings)
        if n > 1:
            upper = dist[np.triu_indices(n, k=1)]
            dist_stats = {
                "min": float(np.min(upper)),
                "mean": float(np.mean(upper)),
                "median": float(np.median(upper)),
                "max": float(np.max(upper)),
            }
        else:
            dist_stats = {}

        labels = DBSCAN(
            eps=DBSCAN_EPS, min_samples=1, metric="precomputed"
        ).fit_predict(dist)
        n_identities = int(len(set(labels)) - (1 if -1 in labels else 0))
        return labels, n_identities, dist_stats


print("FaceProcessor defined.")


class FaceAnalysisApp:

    PANEL_W = 640
    PANEL_H = 480

    # init / UI
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("CITS4402 Face Detection & Analysis")
        self.root.resizable(False, False)
        self.root.configure(bg="#1a252f")
        self.proc = FaceProcessor()
        self.skin_window = None
        self._build_ui()

    def _build_ui(self):
        BG = "#1a252f"

        # Title row
        tk.Label(
            self.root,
            text="Face Detection & Analysis Tool",
            bg=BG,
            fg="#ecf0f1",
            font=("Arial", 16, "bold"),
        ).pack(pady=(14, 2))
        tk.Label(
            self.root,
            text="CITS4402 Computer Vision Project",
            bg=BG,
            fg="#7f8c8d",
            font=("Arial", 10),
        ).pack(pady=(0, 10))

        # ── Image panels ──────────────────────────────────────────────
        panels_frame = tk.Frame(self.root, bg=BG)
        panels_frame.pack(padx=15)

        self.canvas_in = self._make_canvas(panels_frame, "Input Image", col=0)
        self.canvas_out = self._make_canvas(panels_frame, "Output Image", col=1)

        # ── Buttons ───────────────────────────────────────────────────
        bf = tk.Frame(self.root, bg=BG)
        bf.pack(pady=14)

        btn = dict(
            font=("Arial", 12, "bold"),
            width=26,
            height=2,
            relief="flat",
            cursor="hand2",
            bd=0,
            pady=4,
        )

        self.btn_single = tk.Button(
            bf,
            text="A  |  Single Image",
            bg="#2980b9",
            fg="white",
            activebackground="#1f618d",
            command=self._on_single,
            **btn,
        )
        self.btn_single.grid(row=0, column=0, padx=18)

        self.btn_bulk = tk.Button(
            bf,
            text="B  |  Bulk Processing",
            bg="#27ae60",
            fg="white",
            activebackground="#1e8449",
            command=self._on_bulk,
            **btn,
        )
        self.btn_bulk.grid(row=0, column=1, padx=18)

        # ── Log ───────────────────────────────────────────────────────
        lf = tk.LabelFrame(
            self.root,
            text="  Processing Log  ",
            bg=BG,
            fg="#ecf0f1",
            font=("Arial", 10, "bold"),
            padx=6,
            pady=6,
        )
        lf.pack(fill=tk.X, padx=15, pady=(0, 15))

        self.log = scrolledtext.ScrolledText(
            lf,
            height=10,
            wrap=tk.WORD,
            font=("Consolas", 10),
            bg="#0d1117",
            fg="#c9d1d9",
            insertbackground="white",
            relief="flat",
        )
        self.log.pack(fill=tk.X)

    def _make_canvas(self, parent, title: str, col: int) -> tk.Canvas:
        frm = tk.Frame(parent, bg="#1a252f")
        frm.grid(row=0, column=col, padx=12, pady=4)
        tk.Label(
            frm, text=title, bg="#1a252f", fg="#bdc3c7", font=("Arial", 11, "bold")
        ).pack(pady=(0, 4))
        c = tk.Canvas(
            frm,
            width=self.PANEL_W,
            height=self.PANEL_H,
            bg="#2c3e50",
            highlightthickness=2,
            highlightbackground="#2980b9",
        )
        c.pack()
        c.create_text(
            self.PANEL_W // 2,
            self.PANEL_H // 2,
            text="No image loaded",
            fill="#566573",
            font=("Arial", 13),
        )
        return c

    # ──────────────────────────────────────────────────── helpers ─────
    def _log(self, msg: str):
        ts = time.strftime("%H:%M:%S")
        self.log.insert(tk.END, f"[{ts}]  {msg}\n")
        self.log.see(tk.END)
        self.root.update_idletasks()

    def _show(self, canvas: tk.Canvas, img_bgr):
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb)
        r = min(self.PANEL_W / pil.width, self.PANEL_H / pil.height)
        pil = pil.resize((int(pil.width * r), int(pil.height * r)), Image.LANCZOS)
        tk_img = ImageTk.PhotoImage(pil)
        canvas.delete("all")
        canvas.create_image(
            self.PANEL_W // 2, self.PANEL_H // 2, image=tk_img, anchor="center"
        )
        canvas.image = tk_img  # prevent GC

    # ===================== START: Skin Segmentation Preview Window ===================== #
    def _to_tk_image(self, img_bgr, max_size=(720, 520)):
        """Convert a BGR image to a Tk image for preview windows."""
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb)
        max_w, max_h = max_size
        r = min(max_w / pil.width, max_h / pil.height, 1.0)
        pil = pil.resize((int(pil.width * r), int(pil.height * r)), Image.LANCZOS)
        return ImageTk.PhotoImage(pil)

    def _open_skin_window(self, base_img_bgr):
        """Open a separate window to preview skin segmentation results."""
        if self.skin_window is not None and self.skin_window.winfo_exists():
            self.skin_window.destroy()

        self.skin_window = tk.Toplevel(self.root)
        self.skin_window.title("Skin Segmentation Preview")
        self.skin_window.configure(bg="#1a252f")
        self.skin_window.resizable(False, False)
        self.skin_window.images = []

        tk.Label(
            self.skin_window,
            text="Skin Segmentation Preview",
            bg="#1a252f",
            fg="#ecf0f1",
            font=("Arial", 14, "bold"),
        ).pack(pady=(12, 8))
        preview = self.proc.skin_segmented(base_img_bgr)

        tk_img = self._to_tk_image(preview)
        self.skin_window.images.append(tk_img)

        tk.Label(
            self.skin_window,
            text="Auto skin range is applied. Only skin pixels are kept.",
            bg="#1a252f",
            fg="#bdc3c7",
            font=("Arial", 10),
        ).pack(pady=(0, 8))

        tk.Label(
            self.skin_window,
            image=tk_img,
            bg="#1a252f",
            bd=1,
            relief="solid",
        ).pack(padx=12, pady=(0, 12))
    # ====================== END: Skin Segmentation Preview Window ====================== #

    def _disable_buttons(self):
        self.btn_single.config(state=tk.DISABLED)
        self.btn_bulk.config(state=tk.DISABLED)

    def _enable_buttons(self):
        self.btn_single.config(state=tk.NORMAL)
        self.btn_bulk.config(state=tk.NORMAL)

    # ─────────────────────────────────────── Button A – Single Image ──
    def _on_single(self):
        path = filedialog.askopenfilename(
            title="Select an Image",
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff")],
        )
        if not path:
            return

        img = cv2.imread(path)
        if img is None:
            messagebox.showerror("Error", f"Cannot read:\n{path}")
            return

        fname = os.path.basename(path)
        self._log(f"Loaded: {fname}  ({img.shape[1]}×{img.shape[0]} px)")
        self._show(self.canvas_in, img)
        self._disable_buttons()

        try:
            t0 = time.perf_counter()
            out, aligned, info = self.proc.process(img)
            elapsed_ms = (time.perf_counter() - t0) * 1000

            self._show(self.canvas_out, out)

            n = len(aligned)
            self._log(f"Processing time : {elapsed_ms:.1f} ms")
            self._log(f"Faces detected  : {n}")
            self._open_skin_window(img)

            for i, fi in enumerate(info):
                bx = fi["bbox"]
                re, le, nt = fi["landmarks"]
                self._log(f"  Face {i+1}:  bbox [({bx[0]},{bx[1]})→({bx[2]},{bx[3]})]")
                self._log(f"    Right eye : ({re[0]:.1f}, {re[1]:.1f})")
                self._log(f"    Left  eye : ({le[0]:.1f}, {le[1]:.1f})")
                self._log(f"    Nose tip  : ({nt[0]:.1f}, {nt[1]:.1f})")
                self._log(f"    Skin ratio: {fi['skin_ratio']:.3f}")

            if n == 0:
                self._log("⚠  No faces detected.")
            elif n == 1:
                self._log("✔  Result: 1 face detected — valid profile picture.")
            else:
                self._log(
                    f"⚠  Result: {n} faces detected — not a valid profile picture."
                )

        finally:
            self._enable_buttons()
            self._log("─" * 60)

    # ─────────────────────────────────────── Button B – Bulk ──────────
    def _on_bulk(self):
        folder = filedialog.askdirectory(title="Select Folder Containing Images")
        if not folder:
            return

        # ── Prepare / clear output folder ─────────────────────────────
        out_dir = os.path.join(os.path.dirname(folder), "Processed_Images")
        if os.path.exists(out_dir):
            for fn in os.listdir(out_dir):
                fp = os.path.join(out_dir, fn)
                if os.path.isfile(fp):
                    os.remove(fp)
            self._log(f"Cleared: {out_dir}")
        else:
            os.makedirs(out_dir)
            self._log(f"Created: {out_dir}")

        # ── Collect image files ────────────────────────────────────────
        exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
        files = sorted(
            f for f in os.listdir(folder) if os.path.splitext(f.lower())[1] in exts
        )

        if not files:
            self._log("No image files found in the selected folder.")
            messagebox.showwarning("Empty Folder", "No image files found.")
            return

        self._log("Embedding mode  : ArcFace (ONNX)")
        self._log(f"Starting bulk processing — {len(files)} images found.")
        self._disable_buttons()
        t_total = time.perf_counter()

        all_aligned: list = []  # 125×125 BGR crops
        total_faces = 0
        images_done = 0

        try:
            # ── Detection pass ─────────────────────────────────────────
            for idx, fname in enumerate(files):
                img = cv2.imread(os.path.join(folder, fname))
                if img is None:
                    self._log(f"  [SKIP] {fname} – unreadable")
                    continue

                self._show(self.canvas_in, img)
                out, aligned, _ = self.proc.process(img)
                self._show(self.canvas_out, out)

                n = len(aligned)
                total_faces += n
                images_done += 1
                self._log(f"  [{idx+1}/{len(files)}] {fname}: {n} face(s)")
                all_aligned.extend(aligned)

            self._log(
                f"Detection done — {total_faces} faces from {images_done} images."
            )

            if total_faces == 0:
                self._log("No faces detected — clustering skipped.")
                messagebox.showinfo("Done", "No faces detected in any image.")
                return

            # ── Embedding + clustering ─────────────────────────────────
            self._log("Computing face embeddings (this may take a moment)…")
            embeddings = []
            for face in all_aligned:
                emb = self.proc.get_embedding(face)
                embeddings.append(emb)

            self._log(f"Obtained {len(embeddings)} embeddings — clustering…")
            labels, n_identities, dist_stats = self.proc.cluster_faces(embeddings)

            # ── Log distance diagnostics (helps tune eps) ──────────────
            if dist_stats:
                self._log(
                    f"  Pairwise cosine dist — "
                    f"min:{dist_stats['min']:.3f}  "
                    f"median:{dist_stats['median']:.3f}  "
                    f"mean:{dist_stats['mean']:.3f}  "
                    f"max:{dist_stats['max']:.3f}"
                )
                self._log(
                    "  (ideal eps sits between intra-person max and inter-person min)"
                )

            # ── Save: Identity_N_face_M.jpg ────────────────────────────
            id_counters: dict = {}
            for lbl, face in zip(labels, all_aligned):
                id_n = int(lbl) + 1 if lbl >= 0 else 0  # 0 = noise cluster
                id_counters[id_n] = id_counters.get(id_n, 0) + 1
                m = id_counters[id_n]
                save_path = os.path.join(out_dir, f"Identity_{id_n}_face_{m}.jpg")
                cv2.imwrite(save_path, face)

            # ── Summary ────────────────────────────────────────────────
            elapsed = time.perf_counter() - t_total
            summary = (
                f"Total {images_done} images processed in {elapsed:.2f} seconds. "
                f"{total_faces} faces detected corresponding to "
                f"{n_identities} unique identities."
            )
            self._log("=" * 60)
            self._log(summary)
            self._log(f"Aligned faces saved to: {out_dir}")
            self._log("=" * 60)
            messagebox.showinfo("Bulk Processing Complete", summary)

        finally:
            self._enable_buttons()


print("FaceAnalysisApp defined.")


# -- Launch the GUI --
if __name__ == "__main__":
    print("Starting up...")
    root = tk.Tk()
    app = FaceAnalysisApp(root)
    root.mainloop()



#running the code: insert 'python main.py' in the terminal while being in the same directory as main.py
