# Generate aligned grayscale document pairs and training patches.
# Degradations follow Augraphy/ShabbyPages (ink -> paper -> post phases, one random pipeline
# per page, no geometric transform so pairs stay pixel-aligned) and BSRGAN (shuffled
# blur/resize/noise block, final JPEG).
# Run from model: uv run --locked python -m datasets.generate
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from datasets import text

DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "v5"
WIDTH, HEIGHT = 1240, 1754  # A4 at 150 dpi
PATCH_SIZES = (128, 256)
PATCHES_PER_PAGE = 16
TEXT_PATCHES_PER_PAGE = 12
FONTS = Path(__file__).with_name("fonts")
FAMILIES = ("termes", "heros", "bonum", "cursor")
FAMILY_WEIGHTS = (0.4, 0.3, 0.2, 0.1)
KINDS = ("invoice", "letter", "form", "contract", "flyer")
# Severity range and the operations each profile always applies.
PROFILES = {
    "clean_scan": ((0.0, 0.3), ()),
    "office_scan": ((0.2, 0.6), ("blur",)),
    "photocopy": ((0.5, 1.0), ("ink_bleed", "paper", "rollers")),
    "low_resolution": ((0.3, 0.7), ("resize", "jpeg")),
    "fax": ((0.3, 0.8), ("fax",)),
    "damaged": ((0.6, 1.0), ("stains", "crease", "bleed_through")),
}
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
BAYER = np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]]) / 16


@lru_cache(maxsize=64)
def load_font(family: str, size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    style = "bold" if bold else "regular"
    return ImageFont.truetype(FONTS / f"texgyre{family}-{style}.otf", size)


class Canvas:
    # A blank page with a font set and the list of written lines for the manifest.
    def __init__(self, rng: np.random.Generator):
        self.rng = rng
        self.image = Image.new("L", (WIDTH, HEIGHT), 255)
        self.draw = ImageDraw.Draw(self.image)
        self.family = str(rng.choice(FAMILIES, p=FAMILY_WEIGHTS))
        self.size = int(rng.integers(19, 31))
        self.regular = load_font(self.family, self.size)
        self.bold = load_font(self.family, self.size, True)
        self.small = load_font(self.family, max(14, self.size - 7))
        self.margin = int(rng.integers(60, 125))
        self.right = WIDTH - self.margin
        self.bottom = HEIGHT - 150
        self.ink = int(rng.integers(0, 70)) if rng.random() < 0.8 else 0
        self.accent = int(rng.integers(20, 150))
        self.leading = self.size + int(rng.integers(5, 15))
        self.highlight = 0.05 if rng.random() < 0.25 else 0.0  # share of highlighted lines
        self.lines = []

    def write(self, x, y, value, font=None, fill=None, field=None):
        font = font or self.regular
        box = self.draw.textbbox((x, y), value, font=font)
        assert 0 <= box[0] < box[2] <= WIDTH and 0 <= box[1] < box[3] <= HEIGHT, (
            box,
            value,
        )
        self.draw.text(
            (x, y), value, font=font, fill=self.ink if fill is None else fill
        )
        self.lines.append({"text": value, "bbox": box, "field": field})
        return box

    def write_right(self, right, y, value, font=None, **kwargs):
        font = font or self.regular
        return self.write(int(right - font.getlength(value)), y, value, font, **kwargs)

    def fit(self, value, width, font=None) -> str:
        font = font or self.regular
        while value and font.getlength(value) > width:
            value = value[:-1]
        return value.rstrip()

    def wrap(self, value, width, font=None) -> list[list[str]]:
        # Greedy line breaking into rows of words.
        font = font or self.regular
        rows, row = [], []
        for word in value.split():
            if row and font.getlength(" ".join([*row, word])) > width:
                rows.append(row)
                row = [word]
            else:
                row.append(word)
        rows.append(row)
        return rows

    def paragraph(self, x, y, width, value, font=None, justify=True) -> int:
        # Justified lines spread the remaining width between words.
        font = font or self.regular
        rows = self.wrap(value, width, font)
        for index, row in enumerate(rows):
            if y + self.leading > self.bottom:
                break
            last = index == len(rows) - 1
            if self.rng.random() < self.highlight:  # highlighter pen behind the line
                box = self.draw.textbbox((x, y), " ".join(row), font=font)
                right = x + width if justify and not last else box[2]
                self.draw.rectangle((x - 3, box[1] - 3, right + 3, box[3] + 3), fill=int(self.rng.integers(185, 236)))
            if justify and not last and len(row) > 1:
                gap = (width - sum(font.getlength(w) for w in row)) / (len(row) - 1)
                cursor = x
                for word in row:
                    self.draw.text((cursor, y), word, font=font, fill=self.ink)
                    cursor += font.getlength(word) + gap
                box = self.draw.textbbox((x, y), " ".join(row), font=font)
                self.lines.append(
                    {
                        "text": " ".join(row),
                        "bbox": (box[0], box[1], x + width, box[3]),
                        "field": None,
                    }
                )
            else:
                self.write(x, y, " ".join(row), font)
            y += self.leading
        return y + int(self.size * self.rng.uniform(0.6, 1.4))

    def photo(self, x, y, width, height):
        # Procedural continuous-tone picture: multi-scale noise, blurred shapes and a
        # gradient. Teaches the model that gray areas are content, not dirt.
        rng = self.rng
        image = np.zeros((height, width), np.float32)
        for scale in (160, 60, 20):
            image += smooth_noise((height, width), scale, rng) * rng.uniform(0.1, 1.0) * scale**0.5
        image = (image - image.mean()) / (image.std() + 1e-6)
        layer = Image.new("L", (width, height), 128)
        draw = ImageDraw.Draw(layer)
        for _ in range(int(rng.integers(4, 15))):
            cx, cy = rng.integers(0, width), rng.integers(0, height)
            rx, ry = rng.integers(8, max(9, width // 2)), rng.integers(8, max(9, height // 2))
            fill = int(rng.integers(0, 256))
            shape = rng.random()
            if shape < 0.35:
                draw.ellipse((cx - rx, cy - ry, cx + rx, cy + ry), fill=fill)
            elif shape < 0.6:
                draw.rectangle((cx - rx, cy - ry, cx + rx, cy + ry), fill=fill)
            elif shape < 0.85:
                points = rng.integers(0, (width, height), size=(int(rng.integers(3, 7)), 2))
                draw.polygon([tuple(point) for point in points.tolist()], fill=fill)
            else:
                draw.line((cx - rx, cy - ry, cx + rx, cy + ry), fill=fill, width=int(rng.integers(2, 12)))
        layer = layer.filter(ImageFilter.GaussianBlur(float(rng.uniform(0.3, 3))))
        shapes = (np.asarray(layer, np.float32) - 128) / 64
        ramp = np.linspace(-1, 1, width if rng.random() < 0.5 else height, dtype=np.float32)
        ramp = ramp[None, :] if ramp.size == width else ramp[:, None]
        image = image * rng.uniform(0.3, 1.0) + shapes * rng.uniform(0.3, 1.2) + ramp * rng.uniform(-1, 1)
        low, high = rng.uniform(0, 90), rng.uniform(170, 255)
        image = (image - image.min()) / (image.max() - image.min() + 1e-6) * (high - low) + low
        self.image.paste(Image.fromarray(np.uint8(image)), (int(x), int(y)))
        if rng.random() < 0.5:
            self.draw.rectangle((x, y, x + width - 1, y + height - 1), outline=self.ink, width=int(rng.integers(1, 4)))

    def panel(self, x, y, width, value, font=None) -> int:
        # Paragraph in a shaded box, as in notes and summaries.
        font = font or self.regular
        rows = len(self.wrap(value, width - 40, font))
        height = rows * self.leading + 30
        if y + height > self.bottom:
            return y
        self.draw.rectangle((x, y, x + width, y + height), fill=int(self.rng.integers(150, 240)))
        self.paragraph(x + 20, y + 15, width - 40, value, font)
        return y + height + self.leading

    def band(self, x, y, width, label, font=None) -> int:
        # Dark band with white text (section headers, table headers).
        font = font or self.bold
        height = font.size + 16
        self.draw.rectangle((x, y, x + width, y + height), fill=int(self.rng.integers(15, 100)))
        self.write(x + 12, y + 6, self.fit(label, width - 24, font), font, fill=int(self.rng.integers(235, 256)))
        return y + height + 10

    def logo(self, x, y, size):
        rng, fill = self.rng, self.accent
        shape = int(rng.integers(0, 4))
        box = (x, y, x + size, y + size)
        if shape == 0:
            self.draw.ellipse(box, fill=fill)
        elif shape == 1:
            self.draw.rectangle(box, fill=fill)
        elif shape == 2:
            self.draw.polygon(
                [(x + size // 2, y), (x + size, y + size), (x, y + size)], fill=fill
            )
        else:
            self.draw.rounded_rectangle(
                box, radius=size // 4, outline=fill, width=max(3, size // 12)
            )
        initials = "".join(rng.choice(list("ABCDEFGHJKLMNPRSTV"), size=2))
        font = load_font(self.family, size // 3, True)
        self.draw.text(
            (x + size // 2, y + size * 0.6),
            initials,
            font=font,
            fill=255 if shape < 3 else fill,
            anchor="mm",
        )

    def signature(self, x, y, width, height):
        # A smooth random walk drawn as a few pen strokes.
        rng = self.rng
        fill = int(rng.integers(20, 110))
        for _ in range(int(rng.integers(1, 4))):
            steps = int(rng.integers(30, 80))
            angle = np.cumsum(rng.normal(0, 0.6, steps))
            px = np.cumsum(np.cos(angle) * rng.uniform(3, 8)) + np.linspace(
                0, width * rng.uniform(0.4, 1), steps
            )
            py = np.cumsum(np.sin(angle) * rng.uniform(3, 8))
            px = x + np.clip(px - px.min(), 0, width)
            py = y + height / 2 + np.clip(py - py.mean(), -height / 2, height / 2)
            self.draw.line(
                list(zip(px.tolist(), py.tolist())),
                fill=fill,
                width=int(rng.integers(2, 4)),
                joint="curve",
            )

    def stamp(self, x, y):
        # Rotated framed word, pasted with partial opacity over the page.
        rng = self.rng
        label = str(rng.choice(text.STAMPS))
        font = load_font(str(rng.choice(FAMILIES[:2])), int(rng.integers(34, 56)), True)
        width = int(font.getlength(label)) + 40
        layer = Image.new("L", (width + 20, font.size + 70), 0)
        draw = ImageDraw.Draw(layer)
        draw.rounded_rectangle(
            (10, 10, width + 10, font.size + 60), radius=10, outline=255, width=4
        )
        draw.text(
            (width // 2 + 10, font.size // 2 + 30),
            label,
            font=font,
            fill=255,
            anchor="mm",
        )
        if rng.random() < 0.5:
            draw.text(
                (width // 2 + 10, font.size + 48),
                text.date(rng),
                font=load_font("heros", 16),
                fill=255,
                anchor="mm",
            )
        layer = layer.rotate(
            float(rng.uniform(-25, 25)), expand=True, resample=Image.Resampling.BICUBIC
        )
        layer = layer.point(lambda v: int(v * rng.uniform(0.55, 0.9)))
        x = min(x, WIDTH - layer.width)
        y = min(y, HEIGHT - layer.height)
        self.image.paste(
            int(rng.integers(60, 150)), (x, y, x + layer.width, y + layer.height), layer
        )

    def barcode(self, x, y, width, height):
        cursor = x
        while cursor < x + width:
            bar = int(self.rng.integers(1, 5))
            if self.rng.random() < 0.55:
                self.draw.rectangle((cursor, y, cursor + bar - 1, y + height), fill=0)
            cursor += bar

    def checkbox(self, x, y, checked):
        side = self.size - 4
        self.draw.rectangle(
            (x, y + 3, x + side, y + 3 + side), outline=self.ink, width=2
        )
        if checked:
            self.draw.line(
                (x + 3, y + side // 2 + 3, x + side // 2, y + side),
                fill=self.ink,
                width=3,
            )
            self.draw.line(
                (x + side // 2, y + side, x + side + 4, y - 2), fill=self.ink, width=3
            )


def header(page: Canvas, kind: str, layout: int) -> int:
    rng = page.rng
    title_font = load_font(page.family, page.size + int(rng.integers(10, 26)), True)
    title = {
        "invoice": str(
            rng.choice(
                ("Facture", "FACTURE", "Facture n° " + str(rng.integers(100, 9999)))
            )
        ),
        "letter": str(
            rng.choice(("Suivi de votre dossier", "Courrier", "Information importante"))
        ),
        "form": str(
            rng.choice(
                ("Fiche de réception", "Formulaire de demande", "Bon d’intervention")
            )
        ),
        "flyer": str(
            rng.choice(("Fiche produit", "Nouveautés", "Présentation", "Catalogue"))
        ),
        "contract": str(
            rng.choice(
                (
                    "Convention de service",
                    "Contrat de prestation",
                    "Accord de partenariat",
                )
            )
        ),
    }[kind]
    margin, right = page.margin, page.right
    company = str(rng.choice(text.COMPANIES))
    if rng.random() < 0.6:
        size = int(rng.integers(70, 130))
        page.logo(right - size if layout == 0 else margin, 40, size)
    if layout == 0:
        page.draw.rectangle((0, 0, WIDTH, int(rng.integers(8, 30))), fill=page.accent)
        title_x = margin
    elif layout == 1:
        title_x = int((WIDTH - title_font.getlength(title)) / 2)
        page.draw.line((margin, 32, right, 32), fill=page.accent, width=3)
    else:
        title_x = int(right - title_font.getlength(title))
    page.write(title_x, 180, title, title_font)
    y = 190 + title_font.size + 20
    page.write(margin, y, company, page.bold)
    page.write(margin, y + page.leading, text.address(rng), page.small)
    page.write(
        margin,
        y + 2 * page.leading,
        f"Tél. 0{rng.integers(1, 6)} {rng.integers(10, 99)} {rng.integers(10, 99)} {rng.integers(10, 99)} {rng.integers(10, 99)}",
        page.small,
    )
    reference = f"REF-{int(rng.integers(10000000, 99999999))}"
    page.write_right(right, y, reference, field="reference")
    page.write_right(right, y + page.leading, text.date(rng), field="date")
    y += 3 * page.leading + 20
    page.draw.line(
        (margin, y, right, y), fill=page.accent, width=int(rng.integers(1, 4))
    )
    return y + 30


def invoice(page: Canvas, y: int) -> int:
    rng, margin, right = page.rng, page.margin, page.right
    page.write(margin + (right - margin) // 2, y, "Client", page.bold)
    page.write(margin + (right - margin) // 2, y + page.leading, text.name(rng))
    page.write(
        margin + (right - margin) // 2,
        y + 2 * page.leading,
        text.address(rng),
        page.small,
    )
    y += 3 * page.leading + 40
    labels = ["Désignation", "Qté", "PU HT", "Montant HT"]
    if rng.random() < 0.5:
        labels.insert(3, "TVA")
    width = right - margin
    starts = [margin + 12] + [
        margin + int(width * f) for f in np.linspace(0.5, 0.82, len(labels) - 1)
    ]
    grid = int(rng.integers(0, 3))  # 0 none, 1 rows, 2 full grid
    zebra = rng.random() < 0.3
    row_height = page.size + int(rng.integers(14, 30))
    dark = rng.random() < 0.3  # dark header row with white labels
    page.draw.rectangle(
        (margin, y - 8, right, y + row_height - 8),
        fill=int(rng.integers(15, 100) if dark else rng.integers(200, 240)),
    )
    for x, label in zip(starts, labels):
        page.write(x, y, label, page.bold, fill=255 if dark else None)
    total = 0
    top = y - 8
    for row in range(int(rng.integers(3, 14))):
        y += row_height
        if y + 6 * row_height > page.bottom:
            break
        quantity = int(rng.integers(1, 25))
        unit = int(rng.integers(150, 250000))
        total += quantity * unit
        if zebra and row % 2:
            page.draw.rectangle(
                (margin, y - 8, right, y + row_height - 8),
                fill=int(rng.integers(232, 248)),
            )
        values = [
            str(rng.choice(text.ITEMS)),
            str(quantity),
            f"{unit / 100:.2f}".replace(".", ","),
            f"{quantity * unit / 100:.2f}".replace(".", ","),
        ]
        if len(labels) == 5:
            values.insert(3, "20 %")
        for x, value in zip(starts, values):
            page.write(x, y, value)
        if grid:
            page.draw.line(
                (margin, y + row_height - 8, right, y + row_height - 8),
                fill=int(rng.integers(120, 200)),
            )
    if grid == 2:
        page.draw.rectangle(
            (margin, top, right, y + row_height - 8), outline=page.ink, width=2
        )
        for x in starts[1:]:
            page.draw.line(
                (x - 12, top, x - 12, y + row_height - 8),
                fill=int(rng.integers(100, 190)),
            )
    y += row_height + 30
    for label, cents in (
        ("Total HT", total),
        ("TVA 20 %", total // 5),
        ("Total TTC", total + total // 5),
    ):
        page.write(starts[-2] - 40, y, label, page.bold)
        page.write(
            starts[-1],
            y,
            f"{cents / 100:.2f} €".replace(".", ","),
            page.bold,
            field="total" if label == "Total TTC" else None,
        )
        y += page.leading
    y += 30
    if y < page.bottom - 4 * page.leading:
        y = page.paragraph(margin, y, width, text.paragraph(rng, (1, 3)))
    if y < page.bottom - page.leading:
        iban = (
            "IBAN FR76 "
            + " ".join(str(rng.integers(1000, 9999)) for _ in range(5))
            + f" {rng.integers(100, 999)}"
        )
        page.write(
            margin,
            y,
            iban,
            load_font("cursor", page.size) if rng.random() < 0.5 else page.regular,
        )
        y += page.leading
    return y


def letter(page: Canvas, y: int) -> int:
    rng, margin, right = page.rng, page.margin, page.right
    x = margin + int((right - margin) * rng.uniform(0.45, 0.55))
    for value in (text.name(rng), str(rng.choice(text.COMPANIES)), text.address(rng)):
        page.write(x, y, value, page.small if "," in value else page.regular)
        y += page.leading
    y += page.leading
    page.write(x, y, f"{rng.choice(text.CITIES)}, le {text.date(rng)}")
    y += 2 * page.leading
    page.write(margin, y, f"Objet : {rng.choice(text.ITEMS)}", page.bold)
    y += 2 * page.leading
    page.write(
        margin,
        y,
        str(rng.choice(("Madame, Monsieur,", "Cher client,", "Madame,", "Monsieur,"))),
    )
    y += int(1.6 * page.leading)
    justify = rng.random() < 0.7
    if rng.random() < 0.2:
        height = int(rng.integers(150, 350))
        if y + height + 4 * page.leading < page.bottom:
            page.photo(margin, y, int(rng.integers(300, right - margin)), height)
            y += height + page.leading
    for _ in range(int(rng.integers(2, 7))):
        if y > page.bottom - 3 * page.leading:
            break
        if rng.random() < 0.15:
            y = page.panel(margin, y, right - margin, text.paragraph(rng, (1, 3)))
            continue
        y = page.paragraph(
            margin, y, right - margin, text.paragraph(rng), justify=justify
        )
    if y < page.bottom - 5 * page.leading:
        page.write(margin, y, "Veuillez agréer nos salutations distinguées.")
        y += 2 * page.leading
        page.signature(x, y, 260, 90)
        page.write(x, y + 100, text.name(rng))
        y += 100 + page.leading
    return y


def form(page: Canvas, y: int) -> int:
    rng, margin, right = page.rng, page.margin, page.right
    y = page.paragraph(margin, y, right - margin, text.sentence(rng), page.small)
    columns = 2 if rng.random() < 0.5 else 1
    width = (right - margin - 30 * (columns - 1)) // columns
    typed = load_font("cursor", page.size) if rng.random() < 0.5 else page.regular
    labels = [
        "Nom",
        "Prénom",
        "Société",
        "Adresse",
        "Date de réception",
        "Matériel",
        "Référence",
        "Montant",
        "Téléphone",
        "Observations",
    ]
    values = [
        text.pick(rng, text.LAST_NAMES),
        text.pick(rng, text.FIRST_NAMES),
        text.pick(rng, text.COMPANIES),
        text.address(rng),
        text.date(rng),
        text.pick(rng, text.ITEMS),
        f"{rng.integers(100000, 999999)}",
        text.amount(rng),
        f"0{rng.integers(100000000, 999999999)}",
        "RAS",
    ]
    order = rng.permutation(len(labels))[: int(rng.integers(5, len(labels) + 1))]
    box_height = page.size + 22
    for index, field in enumerate(order):
        column = index % columns
        if y + 2 * box_height + 30 > page.bottom:
            break
        x = margin + column * (width + 30)
        page.write(x + 4, y, labels[field], page.bold)
        page.draw.rectangle(
            (x, y + page.leading, x + width, y + page.leading + box_height),
            outline=int(rng.integers(60, 180)),
            width=2,
        )
        value = page.fit(values[field], width - 24, typed)
        if rng.random() < 0.9:
            page.write(x + 12, y + page.leading + 8, value, typed)
        if column == columns - 1:
            y += page.leading + box_height + 26
    if column != columns - 1:
        y += page.leading + box_height + 26
    y += page.leading
    for label in ("Conforme", "À contrôler", "Retour demandé", "Urgent")[
        : int(rng.integers(2, 5))
    ]:
        if y + page.leading > page.bottom:
            break
        page.checkbox(margin, y, rng.random() < 0.4)
        page.write(margin + page.size + 14, y, label)
        y += page.leading + 8
    if y + 150 < page.bottom:
        page.write(margin, y + 10, "Signature :")
        page.draw.rectangle(
            (margin, y + 50, margin + 400, y + 150), outline=150, width=1
        )
        if rng.random() < 0.7:
            page.signature(margin + 20, y + 55, 340, 85)
        y += 170
    return y


def contract(page: Canvas, y: int) -> int:
    rng, margin, right = page.rng, page.margin, page.right
    y = page.paragraph(
        margin,
        y,
        right - margin,
        f"Entre {rng.choice(text.COMPANIES)}, ci-après « le prestataire », et {text.name(rng)}, ci-après « le client », il est convenu ce qui suit.",
    )
    columns = 2 if rng.random() < 0.35 else 1
    width = (right - margin - 40 * (columns - 1)) // columns
    top, column, lowest = y, 0, y
    bands = rng.random() < 0.3
    for article in range(1, int(rng.integers(4, 11))):
        if y > page.bottom - 4 * page.leading:
            if column + 1 >= columns:
                break
            column, y = column + 1, top
        x = margin + column * (width + 40)
        title = f"Article {article} · {rng.choice(text.ITEMS)}"
        if bands:
            y = page.band(x, y, width, title)
        else:
            page.write(x, y, page.fit(title, width, page.bold), page.bold)
            y += page.leading
        y = page.paragraph(x, y, width, text.paragraph(rng, (1, 4)))
        lowest = max(lowest, y)
    y = lowest + page.leading
    if y + 160 < page.bottom:
        for x, label in (
            (margin, "Pour le prestataire"),
            (margin + (right - margin) // 2, "Pour le client"),
        ):
            page.write(x, y, label)
            if rng.random() < 0.8:
                page.signature(x, y + page.leading, 300, 90)
        y += 160
    return y


def flyer(page: Canvas, y: int) -> int:
    # Product sheet: pictures with captions, description and price list.
    rng, margin, right = page.rng, page.margin, page.right
    width = right - margin
    count = int(rng.integers(1, 4))
    gap = 30
    picture = (width - gap * (count - 1)) // count
    height = int(rng.integers(220, 560 if count == 1 else 380))
    for index in range(count):
        x = margin + index * (picture + gap)
        page.photo(x, y, picture, height)
        caption = page.fit(f"Figure {index + 1} · {rng.choice(text.ITEMS)}", picture, page.small)
        page.write(x, y + height + 10, caption, page.small)
    y += height + page.leading + 30
    if rng.random() < 0.5:
        y = page.band(margin, y, width, str(rng.choice(text.ITEMS)))
    columns = 2 if rng.random() < 0.5 else 1
    column_width = (width - 40 * (columns - 1)) // columns
    lowest = y
    for column in range(columns):
        lowest = max(lowest, page.paragraph(margin + column * (column_width + 40), y, column_width, text.paragraph(rng, (2, 4))))
    y = lowest
    if rng.random() < 0.4:
        y = page.panel(margin, y, width, text.paragraph(rng, (1, 2)))
    for item in rng.choice(text.ITEMS, size=int(rng.integers(2, 7)), replace=False):
        if y + page.leading > page.bottom:
            break
        price = text.amount(rng)
        label = page.fit(str(item), width - page.regular.getlength(price) - 60)
        page.write(margin, y, label)
        dots_start = margin + page.regular.getlength(label) + 15
        dots_end = right - page.regular.getlength(price) - 15
        if dots_end > dots_start:
            page.draw.line((dots_start, y + page.size - 4, dots_end, y + page.size - 4), fill=int(rng.integers(120, 200)), width=1)
        page.write_right(right, y, price)
        y += page.leading
    return y


def render_page(
    kind: str, layout: int, rng: np.random.Generator
) -> tuple[Image.Image, list[dict]]:
    page = Canvas(rng)
    y = header(page, kind, layout)
    kinds = {"invoice": invoice, "letter": letter, "form": form, "contract": contract, "flyer": flyer}
    kinds[kind](page, y)
    if rng.random() < 0.3:
        page.stamp(
            int(rng.integers(page.margin, WIDTH // 2)),
            int(rng.integers(HEIGHT // 3, HEIGHT - 300)),
        )
    if rng.random() < 0.2:
        page.barcode(page.right - 300, HEIGHT - 135, 300, 60)
    footer = HEIGHT - 105
    page.draw.line(
        (page.margin, footer - 12, page.right, footer - 12),
        fill=int(rng.integers(120, 220)),
    )
    siret = f"SIRET {rng.integers(100, 999)} {rng.integers(100, 999)} {rng.integers(100, 999)} {rng.integers(10000, 99999)}"
    page.write(
        page.margin, footer, f"{rng.choice(text.COMPANIES)} · {siret}", page.small
    )
    if rng.random() < 0.6:
        page.write(
            page.margin,
            footer + page.small.size + 8,
            f"Page 1 / {rng.integers(1, 4)}",
            page.small,
        )
    return page.image, page.lines


def gaussian(image: np.ndarray, sigma: float) -> np.ndarray:
    # PIL only blurs 8-bit images, so blur a 16x scaled copy in two 8-bit halves.
    if sigma <= 0:
        return image
    scaled = np.clip(image, 0, 255) * 16
    high, low = np.divmod(scaled.astype(np.uint16), 256)
    blur = ImageFilter.GaussianBlur(sigma)
    high = np.asarray(Image.fromarray(high.astype(np.uint8)).filter(blur), np.float32)
    low = np.asarray(Image.fromarray(low.astype(np.uint8)).filter(blur), np.float32)
    return (high * 256 + low) / 16


def smooth_noise(
    shape: tuple[int, int], scale: float, rng: np.random.Generator
) -> np.ndarray:
    # Zero-mean noise varying over about `scale` pixels, in roughly [-1, 1].
    grid = (max(2, int(shape[0] / scale) + 2), max(2, int(shape[1] / scale) + 2))
    noise = Image.fromarray(rng.normal(0, 1, grid).astype(np.float32))
    return (
        np.asarray(noise.resize(shape[::-1], Image.Resampling.BICUBIC), np.float32) / 2
    )


def jpeg(image: np.ndarray, quality: int) -> np.ndarray:
    buffer = BytesIO()
    Image.fromarray(np.uint8(np.clip(image, 0, 255).round())).save(
        buffer, "JPEG", quality=quality
    )
    buffer.seek(0)
    return np.asarray(Image.open(buffer), np.float32)


def degrade(
    clean: np.ndarray, profile: str, rng: np.random.Generator
) -> tuple[np.ndarray, dict]:
    # clean: (H, W) uint8 page or patch. Returns the aligned degraded uint8 image and its parameters.
    (low, high), forced = PROFILES[profile]
    severity = float(rng.uniform(low, high))
    height, width = clean.shape
    params = {"severity": severity}

    def chance(name, base):
        return name in forced or rng.random() < base * (0.4 + severity)

    # Ink phase: work on the ink density (0 paper, 255 black).
    ink = 255 - clean.astype(np.float32)
    source = Image.fromarray(clean)
    if chance("ink_bleed", 0.35):
        params["ink_bleed"] = alpha = float(rng.uniform(0.2, 0.6))
        ink += alpha * (
            255 - np.asarray(source.filter(ImageFilter.MinFilter(3)), np.float32) - ink
        )
    elif chance("ink_thin", 0.12):
        params["ink_thin"] = alpha = float(rng.uniform(0.2, 0.5))
        ink += alpha * (
            255 - np.asarray(source.filter(ImageFilter.MaxFilter(3)), np.float32) - ink
        )
    if chance("low_ink", 0.3):
        scale = float(rng.uniform(3, 20))
        depth = float(rng.uniform(0.3, 0.85))
        mask = np.clip(
            smooth_noise(clean.shape, scale, rng) * 3 - rng.uniform(0, 1.5), 0, 1
        )
        if rng.random() < 0.3:
            period = int(rng.integers(8, 33))
            mask = np.maximum(mask, (np.arange(height)[:, None] % period < 2) * 0.8)
        ink *= 1 - depth * mask
        params["low_ink"] = {"scale": scale, "depth": depth}
    params["ink_scale"] = ink_scale = float(rng.uniform(0.95 - 0.35 * severity, 1.05))
    ink *= ink_scale
    if chance("bleed_through", 0.25):
        alpha, sigma = float(rng.uniform(0.04, 0.2)), float(rng.uniform(1.5, 4))
        shift = int(rng.integers(0, max(1, height // 4)))
        ink += alpha * gaussian(
            np.roll(255 - clean[:, ::-1].astype(np.float32), shift, axis=0), sigma
        )
        params["bleed_through"] = {"alpha": alpha, "sigma": sigma}

    # Paper phase: reflectance of the paper, then multiplied by the ink transmittance.
    paper = np.full(clean.shape, 255 - rng.uniform(0, 30 * severity), np.float32)
    if chance("paper", 0.5):
        fine, coarse = (
            float(rng.uniform(1, 2 + 5 * severity)),
            float(rng.uniform(1, 2 + 6 * severity)),
        )
        paper += fine * smooth_noise(clean.shape, 3, rng) + coarse * smooth_noise(
            clean.shape, 80, rng
        )
        params["paper"] = {"fine": fine, "coarse": coarse}
    if chance("illumination", 0.6):
        x = np.linspace(-1, 1, width, dtype=np.float32)[None, :]
        y = np.linspace(-1, 1, height, dtype=np.float32)[:, None]
        cx, cy = rng.uniform(-0.8, 0.8, 2)
        strength = float(rng.uniform(2, 6 + 24 * severity))
        paper -= strength * ((x - cx) ** 2 + 0.3 * (y - cy) ** 2)
        params["illumination"] = strength
    if chance("edge_shadow", 0.12):
        side = int(rng.integers(0, 4))
        size = (width, height)[side % 2]
        depth, extent = (
            float(rng.uniform(30, 120)),
            float(rng.uniform(0.02, 0.12) * size),
        )
        ramp = depth * np.exp(-np.arange(size, dtype=np.float32) / extent)
        ramp = ramp if side < 2 else ramp[::-1]
        paper -= ramp[None, :] if side % 2 == 0 else ramp[:, None]
        params["edge_shadow"] = {"side": side, "depth": depth}
    if chance("stains", 0.15):
        stains = np.zeros(clean.shape, np.float32)
        layer = Image.new("L", (width, height), 0)
        draw = ImageDraw.Draw(layer)
        for _ in range(int(rng.integers(1, 5))):
            cx, cy = rng.integers(0, width), rng.integers(0, height)
            rx, ry = rng.integers(15, 160, 2)
            draw.ellipse(
                (cx - rx, cy - ry, cx + rx, cy + ry),
                fill=int(rng.integers(80, 255)),
                outline=255,
                width=int(rng.integers(1, 8)),
            )
        stains = np.asarray(
            layer.filter(ImageFilter.GaussianBlur(float(rng.uniform(2, 15)))),
            np.float32,
        )
        darkness = float(rng.uniform(0.04, 0.25))
        paper *= 1 - darkness * stains / 255
        params["stains"] = darkness
    if chance("crease", 0.1):
        vertical = rng.random() < 0.5
        size = width if vertical else height
        position, spread = rng.uniform(0.15, 0.85) * size, float(rng.uniform(1.5, 6))
        distance = np.arange(size, dtype=np.float32) - position
        profile_ = -rng.uniform(10, 45) * np.exp(
            -((distance / spread) ** 2)
        ) + rng.uniform(0, 10) * np.exp(-(((distance - 2 * spread) / spread) ** 2))
        paper += profile_[None, :] if vertical else profile_[:, None]
        params["crease"] = {"vertical": bool(vertical), "position": float(position)}
    if chance("rollers", 0.12):
        streaks = np.zeros(width, np.float32)
        for _ in range(int(rng.integers(1, 8))):
            x0 = int(rng.integers(0, width))
            streaks[x0 : x0 + int(rng.integers(1, 6))] = rng.uniform(10, 60)
        along = np.clip(0.6 + smooth_noise(clean.shape, 40, rng), 0, 1)
        paper -= streaks[None, :] * along
        params["rollers"] = int((streaks > 0).sum())
    image = np.clip(paper, 0, 255) * (1 - np.clip(ink, 0, 255) / 255)
    if chance("speckles", 0.3):
        density = float(rng.uniform(2e-5, 4e-4))
        dots = Image.fromarray(np.uint8(rng.random(clean.shape) < density) * 255)
        if rng.random() < 0.5:
            dots = dots.filter(ImageFilter.MaxFilter(3))
        image -= np.asarray(dots, np.float32) / 255 * rng.uniform(60, 200)
        params["speckles"] = density

    # Scanner phase: blur, resampling and sensor noise in a random order (BSRGAN).
    for operation in rng.permutation(["blur", "resize", "noise"]).tolist():
        if operation == "blur" and chance("blur", 0.7):
            sigma = float(rng.uniform(0.3, 0.6 + 1.4 * severity))
            image = gaussian(image, sigma)
            if rng.random() < 0.12:
                length = int(rng.integers(2, 6))
                image = np.mean(
                    [
                        np.roll(image, k, axis=int(rng.integers(0, 2)))
                        for k in range(length)
                    ],
                    axis=0,
                )
            params["blur"] = sigma
        elif operation == "resize" and chance("resize", 0.25):
            scale = float(rng.uniform(0.4, 0.85))
            filters = (
                Image.Resampling.BOX,
                Image.Resampling.BILINEAR,
                Image.Resampling.BICUBIC,
                Image.Resampling.LANCZOS,
            )
            small = Image.fromarray(np.uint8(np.clip(image, 0, 255))).resize(
                (max(1, round(width * scale)), max(1, round(height * scale))),
                filters[int(rng.integers(0, 4))],
            )
            image = np.asarray(
                small.resize((width, height), filters[int(rng.integers(1, 4))]),
                np.float32,
            )
            params["resize"] = scale
        elif operation == "noise" and chance("noise", 0.8):
            sigma = float(rng.uniform(0.5, 2 + 6 * severity))
            noise = rng.normal(0, 1, clean.shape).astype(np.float32)
            if rng.random() < 0.3:  # signal dependent (shot) noise
                noise *= np.sqrt(np.clip(image, 1, 255) / 255) * 1.5
            image += sigma * noise
            if rng.random() < 0.3:
                image += rng.normal(0, rng.uniform(0.3, 3), (height, 1)).astype(
                    np.float32
                )
            params["noise"] = sigma
    if chance("contrast", 0.3):
        gamma, contrast = float(rng.uniform(0.75, 1.3)), float(rng.uniform(0.8, 1.2))
        image = 255 * (np.clip(image, 0, 255) / 255) ** gamma
        image = (image - 128) * contrast + 128
        params["contrast"] = {"gamma": gamma, "contrast": contrast}
    if chance("fax", 0.03):
        threshold = float(rng.uniform(110, 175))
        if rng.random() < 0.3:
            bayer = np.tile(BAYER, (height // 4 + 1, width // 4 + 1))[:height, :width]
            image = np.where(
                image > 255 * bayer * 0.6 + threshold * 0.4, 255, 0
            ).astype(np.float32)
        else:
            image = np.where(image > threshold, 255, 0).astype(np.float32)
        params["fax"] = threshold
    if chance("jpeg", 0.6):
        qualities = [int(rng.integers(30 + int(40 * (1 - severity)), 96))]
        if rng.random() < 0.25:
            qualities.insert(0, int(rng.integers(50, 96)))
        for quality in qualities:
            image = jpeg(image, quality)
        params["jpeg"] = qualities
    return np.uint8(np.clip(image, 0, 255).round()), params


def corrupt(
    page: Image.Image, profile: str, rng: np.random.Generator
) -> tuple[Image.Image, dict]:
    noisy, params = degrade(np.asarray(page.convert("L")), profile, rng)
    return Image.fromarray(noisy), params


def sample_patches(
    clean: np.ndarray, size: int, rng: np.random.Generator
) -> list[tuple[int, int]]:
    text_positions, background = [], []
    height, width = clean.shape
    if min(width, height) < size:
        raise ValueError(
            f"Image of size {width}x{height} is smaller than the {size}px patches"
        )
    xs = np.unique(
        np.linspace(0, width - size, max(4, width // (size // 2)), dtype=int)
    )
    ys = np.unique(
        np.linspace(0, height - size, max(4, height // (size // 2)), dtype=int)
    )
    for y in ys.tolist():
        for x in xs.tolist():
            patch = clean[y : y + size, x : x + size]
            pool = text_positions if np.mean(patch < 180) >= 0.02 else background
            pool.append((x, y))
    rng.shuffle(text_positions)
    rng.shuffle(background)
    return (
        text_positions[:TEXT_PATCHES_PER_PAGE]
        + background
        + text_positions[TEXT_PATCHES_PER_PAGE:]
    )[:PATCHES_PER_PAGE]


def make_page(task: tuple) -> tuple[np.ndarray, dict]:
    # Render (or import), degrade, save one page and cut its aligned patches.
    seed, directory, index, source, paired, patch_size = task
    rng = np.random.default_rng(seed)
    kind = KINDS[index % len(KINDS)]
    layout = int(rng.integers(0, 3))
    # 5 kinds and 6 profiles are coprime: every (kind, profile) pair appears every 30 pages.
    profile = list(PROFILES)[index % len(PROFILES)]
    if source:
        with Image.open(source) as image:
            clean = image.convert("L")
        kind, layout, lines = "imported", None, []
    else:
        clean, lines = render_page(kind, layout, rng)
    if paired:
        with Image.open(paired) as image:
            noisy = image.convert("L")
        profile, parameters = "imported_pair", {}
    else:
        noisy, parameters = corrupt(clean, profile, rng)
    assert noisy.size == clean.size and noisy.mode == clean.mode == "L", (
        directory,
        index,
    )
    filename = f"page_{index:04d}.png"
    clean.save(directory / "clean" / filename)
    noisy.save(directory / "noisy" / filename)
    pixels = np.stack((np.asarray(noisy), np.asarray(clean)))  # (degraded/clean, H, W)
    positions = sample_patches(pixels[1], patch_size, rng)
    if len(positions) != PATCHES_PER_PAGE:
        raise ValueError(
            f"Too few distinct patches in {source or filename} at size {patch_size}"
        )
    patches = np.stack(
        [pixels[:, y : y + patch_size, x : x + patch_size] for x, y in positions]
    )
    record = {
        "filename": filename,
        "kind": kind,
        "layout": layout,
        "profile": profile,
        "seed": seed,
        "source": str(source) if source else "synthetic",
        "patch_size": patch_size,
        "parameters": parameters,
        "lines": lines,
        "patches": positions,
    }
    return patches, record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate paired clean and degraded documents."
    )
    parser.add_argument("--output", type=Path, default=DATA_DIR)
    parser.add_argument(
        "--source",
        type=Path,
        help="Local pages in train/clean, val/clean and test/clean",
    )
    parser.add_argument("--patch-size", type=int, choices=PATCH_SIZES, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--pages",
        nargs=3,
        type=int,
        default=(600, 60, 60),
        metavar=("TRAIN", "VAL", "TEST"),
    )
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    args = parser.parse_args()
    if min(args.pages) < 1:
        parser.error("--pages requires a positive count for each split")
    if args.seed < 0:
        parser.error("--seed must be nonnegative")
    sources = {}
    if args.source:
        for split in ("train", "val", "test"):
            directory = args.source / split
            clean_paths = sorted(
                p
                for p in (directory / "clean").glob("*")
                if p.suffix.lower() in IMAGE_SUFFIXES
            )
            if not clean_paths:
                parser.error(f"No source images in {directory / 'clean'}")
            noisy_dir = directory / "noisy"
            if noisy_dir.exists():
                missing = [
                    p.name for p in clean_paths if not (noisy_dir / p.name).is_file()
                ]
                if missing:
                    parser.error(
                        f"Missing degraded counterparts in {noisy_dir}: {missing[:5]}"
                    )
            sources[split] = clean_paths
    args.output.mkdir(parents=True, exist_ok=False)
    print(f"Seed: {args.seed}", flush=True)

    with ProcessPoolExecutor(args.workers) as executor:
        for split_index, (split, page_count) in enumerate(
            zip(("train", "val", "test"), args.pages)
        ):
            source_paths = sources.get(split, [])
            if source_paths:
                page_count = len(source_paths)
            directory = args.output / split
            (directory / "clean").mkdir(parents=True)
            (directory / "noisy").mkdir()
            tasks = []
            for index in range(page_count):
                source = source_paths[index] if source_paths else None
                paired = args.source / split / "noisy" / source.name if source else None
                tasks.append(
                    (
                        [args.seed, split_index, index],
                        directory,
                        index,
                        source,
                        paired if paired and paired.is_file() else None,
                        args.patch_size,
                    )
                )
            patches = np.lib.format.open_memmap(
                directory / "patches.npy",
                mode="w+",
                dtype=np.uint8,
                shape=(
                    page_count * PATCHES_PER_PAGE,
                    2,
                    args.patch_size,
                    args.patch_size,
                ),
            )
            with (directory / "manifest.jsonl").open("w") as manifest:
                for index, (page_patches, record) in enumerate(
                    executor.map(make_page, tasks)
                ):
                    patches[
                        index * PATCHES_PER_PAGE : (index + 1) * PATCHES_PER_PAGE
                    ] = page_patches
                    if args.source and record["source"] != "synthetic":
                        record["source"] = str(
                            Path(record["source"]).relative_to(args.source)
                        )
                    print(json.dumps(record, ensure_ascii=False), file=manifest)
            patches.flush()
            print(
                f"{split}: {page_count} pages, {len(patches)} paired patches",
                flush=True,
            )
