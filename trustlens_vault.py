"""
TrustLens Vault
Offline Image Security and Integrity Auditing System

Run:
    python -m streamlit run trustlens_vault.py
"""

import base64
import csv
import hashlib
import io
import json
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC
from PIL import ExifTags, Image

APP_TITLE = "TrustLens Vault"
DB_PATH = "trustlens_vault.db"
VAULT_DIR = Path("vault")
VAULT_DIR.mkdir(exist_ok=True)

SUPPORTED_TYPES = ["png", "jpg", "jpeg", "bmp", "webp"]
MAX_FILE_BYTES = 25 * 1024 * 1024

KDF_ITERATIONS = 390000
ALGORITHM = "AES-256-GCM"
KDF_NAME = "PBKDF2-HMAC-SHA256"

STEGO_MAGIC = b"TLV1"
STEGO_HEADER_BYTES = 4 + 16 + 12 + 4


def now_iso():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ------------------------------
# Database
# ------------------------------

def init_database():
    connection = sqlite3.connect(DB_PATH)
    cursor = connection.cursor()

    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS scans (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            file_name TEXT,
            file_size INTEGER,
            sha256 TEXT,
            perceptual_hash TEXT,
            risk_score INTEGER,
            risk_level TEXT,
            findings TEXT,
            scan_time TEXT,
            user_notes TEXT
        )
        """
    )

    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS vault_records (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            original_file_name TEXT,
            encrypted_file_name TEXT,
            original_sha256 TEXT,
            perceptual_hash TEXT,
            algorithm TEXT,
            kdf TEXT,
            created_at TEXT,
            last_decrypted_at TEXT,
            last_integrity_status TEXT
        )
        """
    )

    connection.commit()
    connection.close()


def save_scan_record(record):
    connection = sqlite3.connect(DB_PATH)
    cursor = connection.cursor()
    cursor.execute(
        """
        INSERT INTO scans
        (file_name, file_size, sha256, perceptual_hash, risk_score,
         risk_level, findings, scan_time, user_notes)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            record["file_name"],
            record["file_size"],
            record["sha256"],
            record["perceptual_hash"],
            record["risk_score"],
            record["risk_level"],
            json.dumps(record["findings"]),
            record["scan_time"],
            record["user_notes"],
        ),
    )
    connection.commit()
    record_id = cursor.lastrowid
    connection.close()
    return record_id


def save_vault_record(record):
    connection = sqlite3.connect(DB_PATH)
    cursor = connection.cursor()
    cursor.execute(
        """
        INSERT INTO vault_records
        (original_file_name, encrypted_file_name, original_sha256,
         perceptual_hash, algorithm, kdf, created_at,
         last_decrypted_at, last_integrity_status)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            record["original_file_name"],
            record["encrypted_file_name"],
            record["original_sha256"],
            record["perceptual_hash"],
            record["algorithm"],
            record["kdf"],
            record["created_at"],
            "",
            "",
        ),
    )
    connection.commit()
    record_id = cursor.lastrowid
    connection.close()
    return record_id


def update_vault_after_decryption(encrypted_file_name, status):
    connection = sqlite3.connect(DB_PATH)
    cursor = connection.cursor()
    cursor.execute(
        """
        UPDATE vault_records
        SET last_decrypted_at = ?, last_integrity_status = ?
        WHERE encrypted_file_name = ?
        """,
        (now_iso(), status, encrypted_file_name),
    )
    connection.commit()
    connection.close()


def read_table(query):
    connection = sqlite3.connect(DB_PATH)
    table = pd.read_sql_query(query, connection)
    connection.close()
    return table


# ------------------------------
# Hashing helpers
# ------------------------------

def calculate_sha256(data):
    return hashlib.sha256(data).hexdigest()


def calculate_perceptual_hash(image, hash_size=8):
    gray = image.convert("L").resize(
        (hash_size, hash_size), Image.Resampling.LANCZOS
    )
    pixels = np.array(gray, dtype=np.float64)
    bits = pixels > pixels.mean()
    return "".join("1" if bit else "0" for bit in bits.flatten())


def hamming_distance(hash_one, hash_two):
    if len(hash_one) != len(hash_two):
        return None
    return sum(a != b for a, b in zip(hash_one, hash_two))


# ------------------------------
# Image analysis
# ------------------------------

def calculate_entropy(values):
    _, counts = np.unique(values, return_counts=True)
    probabilities = counts / counts.sum()
    return float(-np.sum(probabilities * np.log2(probabilities)))


def analyse_lsb(image):
    pixel_array = np.array(image.convert("RGB"), dtype=np.uint8)
    lsb_bits = (pixel_array & 1).flatten()

    entropy = calculate_entropy(lsb_bits)
    ones_ratio = float(lsb_bits.mean())

    score = 0
    if entropy > 0.9995:
        score += 15
    elif entropy > 0.998:
        score += 8

    if 0.49 <= ones_ratio <= 0.51:
        score += 5

    if score > 0:
        explanation = (
            "LSB bits look very random. This is common in natural photos, "
            "but it can also indicate hidden data. It is an indicator, not proof."
        )
    else:
        explanation = "LSB statistics do not show an obvious anomaly."

    return {
        "lsb_entropy": round(entropy, 6),
        "lsb_ones_ratio": round(ones_ratio, 6),
        "indicator_score": score,
        "explanation": explanation,
    }


def lsb_plane_image(image, max_side=512):
    red_channel = np.array(image.convert("RGB"), dtype=np.uint8)[:, :, 0] & 1
    plane = Image.fromarray((red_channel * 255).astype(np.uint8))
    plane.thumbnail((max_side, max_side), Image.Resampling.NEAREST)
    return plane


def has_trustlens_marker(image):
    flat = np.array(image.convert("RGB"), dtype=np.uint8).flatten()
    if flat.size < 32:
        return False
    marker = np.packbits(flat[:32] & 1).tobytes()
    return marker == STEGO_MAGIC


def trailing_data_size(file_bytes):
    if file_bytes[:8] == b"\x89PNG\r\n\x1a\n":
        position = file_bytes.rfind(b"IEND")
        if position == -1:
            return 0
        return max(0, len(file_bytes) - (position + 8))

    if file_bytes[:2] == b"\xff\xd8":
        position = file_bytes.rfind(b"\xff\xd9")
        if position == -1:
            return 0
        return max(0, len(file_bytes) - (position + 2))

    return 0


def extract_metadata(image):
    metadata = {}
    try:
        for tag_id, value in image.getexif().items():
            tag_name = ExifTags.TAGS.get(tag_id, tag_id)
            metadata[str(tag_name)] = str(value)[:200]
    except Exception:
        metadata["error"] = "Metadata could not be read."
    return metadata


def get_risk_level(score):
    if score <= 24:
        return "Low"
    if score <= 59:
        return "Medium"
    return "High"


def analyse_image(file_bytes, file_name):
    sha256_hash = calculate_sha256(file_bytes)

    try:
        image = Image.open(io.BytesIO(file_bytes))
        image.load()
    except Exception as error:
        return {
            "file_name": file_name,
            "file_size": len(file_bytes),
            "sha256": sha256_hash,
            "perceptual_hash": "",
            "metadata": {},
            "lsb_analysis": {},
            "findings": [
                {
                    "finding": "Invalid or unsupported image",
                    "evidence": str(error),
                    "score": 100,
                    "explanation": "The file could not be opened as a valid image.",
                }
            ],
            "risk_score": 100,
            "risk_level": "High",
            "scan_time": now_iso(),
            "user_notes": "",
            "image": None,
        }

    findings = []

    metadata = extract_metadata(image)
    if not metadata or "error" in metadata:
        findings.append(
            {
                "finding": "Metadata missing or unreadable",
                "evidence": "No usable EXIF metadata was found.",
                "score": 10,
                "explanation": (
                    "Missing metadata is common after editing or sharing, "
                    "but it reduces traceability."
                ),
            }
        )
    else:
        software_fields = [
            field
            for field in ["Software", "ProcessingSoftware", "Artist"]
            if field in metadata
        ]
        if software_fields:
            findings.append(
                {
                    "finding": "Editing or authoring software detected",
                    "evidence": ", ".join(software_fields),
                    "score": 10,
                    "explanation": (
                        "Software-related metadata is present. "
                        "This does not prove manipulation."
                    ),
                }
            )

    trailing_bytes = trailing_data_size(file_bytes)
    if trailing_bytes > 4:
        findings.append(
            {
                "finding": "Data found after image end marker",
                "evidence": f"{trailing_bytes} extra bytes after the image data.",
                "score": 25,
                "explanation": (
                    "Extra bytes after the end of the image can indicate appended "
                    "data. This is an indicator, not proof."
                ),
            }
        )

    lsb_result = analyse_lsb(image)
    if lsb_result["indicator_score"] > 0:
        findings.append(
            {
                "finding": "Unusual LSB statistics",
                "evidence": (
                    f"LSB entropy: {lsb_result['lsb_entropy']}, "
                    f"ones ratio: {lsb_result['lsb_ones_ratio']}"
                ),
                "score": lsb_result["indicator_score"],
                "explanation": lsb_result["explanation"],
            }
        )

    if has_trustlens_marker(image):
        findings.append(
            {
                "finding": "TrustLens hidden-message marker found",
                "evidence": "The first pixel bits match the TrustLens marker.",
                "score": 40,
                "explanation": (
                    "This image appears to contain a message hidden by TrustLens Vault. "
                    "Use the Reveal tab with the password to read it."
                ),
            }
        )

    total_score = min(100, sum(item["score"] for item in findings))

    return {
        "file_name": file_name,
        "file_size": len(file_bytes),
        "sha256": sha256_hash,
        "perceptual_hash": calculate_perceptual_hash(image),
        "metadata": metadata,
        "lsb_analysis": lsb_result,
        "findings": findings,
        "risk_score": total_score,
        "risk_level": get_risk_level(total_score),
        "scan_time": now_iso(),
        "user_notes": "",
        "image": image,
    }


# ------------------------------
# Encryption and decryption
# ------------------------------

def derive_key(password, salt):
    key_deriver = PBKDF2HMAC(
        algorithm=hashes.SHA256(),
        length=32,
        salt=salt,
        iterations=KDF_ITERATIONS,
    )
    return key_deriver.derive(password.encode("utf-8"))


def encrypt_image_bytes(file_bytes, password, original_sha256):
    salt = os.urandom(16)
    nonce = os.urandom(12)
    key = derive_key(password, salt)

    ciphertext = AESGCM(key).encrypt(
        nonce, file_bytes, original_sha256.encode("utf-8")
    )

    envelope = {
        "version": 2,
        "algorithm": ALGORITHM,
        "kdf": KDF_NAME,
        "kdf_iterations": KDF_ITERATIONS,
        "original_sha256": original_sha256,
        "salt": base64.b64encode(salt).decode("utf-8"),
        "nonce": base64.b64encode(nonce).decode("utf-8"),
        "ciphertext": base64.b64encode(ciphertext).decode("utf-8"),
        "created_at": now_iso(),
    }

    return json.dumps(envelope).encode("utf-8")


def decrypt_image_bytes(encrypted_bytes, password):
    try:
        envelope = json.loads(encrypted_bytes.decode("utf-8"))
        salt = base64.b64decode(envelope["salt"])
        nonce = base64.b64decode(envelope["nonce"])
        ciphertext = base64.b64decode(envelope["ciphertext"])
        stored_hash = envelope["original_sha256"]
        iterations = int(envelope.get("kdf_iterations", KDF_ITERATIONS))
    except Exception:
        return None, None, "Invalid TrustLens Vault encrypted file."

    try:
        key_deriver = PBKDF2HMAC(
            algorithm=hashes.SHA256(),
            length=32,
            salt=salt,
            iterations=iterations,
        )
        key = key_deriver.derive(password.encode("utf-8"))
        plaintext = AESGCM(key).decrypt(
            nonce, ciphertext, stored_hash.encode("utf-8")
        )
        return plaintext, stored_hash, "Decryption successful."
    except Exception:
        return None, None, "Decryption failed. Wrong password or the file was modified."


# ------------------------------
# Hide and reveal text (LSB)
# ------------------------------

def embed_text_in_image(file_bytes, message, password):
    image = Image.open(io.BytesIO(file_bytes)).convert("RGB")
    pixel_array = np.array(image, dtype=np.uint8)
    flat_pixels = pixel_array.flatten()

    salt = os.urandom(16)
    nonce = os.urandom(12)
    key = derive_key(password, salt)
    ciphertext = AESGCM(key).encrypt(nonce, message.encode("utf-8"), None)

    payload = (
        STEGO_MAGIC
        + salt
        + nonce
        + len(ciphertext).to_bytes(4, "big")
        + ciphertext
    )

    bits = np.unpackbits(np.frombuffer(payload, dtype=np.uint8))

    if bits.size > flat_pixels.size:
        raise ValueError(
            "Message is too long for this image. Use a larger image or a shorter message."
        )

    flat_pixels[: bits.size] = (flat_pixels[: bits.size] & 0xFE) | bits
    stego_array = flat_pixels.reshape(pixel_array.shape)

    output = io.BytesIO()
    Image.fromarray(stego_array).save(output, format="PNG")
    return output.getvalue()


def extract_text_from_image(file_bytes, password):
    try:
        image = Image.open(io.BytesIO(file_bytes)).convert("RGB")
        flat_pixels = np.array(image, dtype=np.uint8).flatten()

        if flat_pixels.size < STEGO_HEADER_BYTES * 8:
            return None, "Image is too small to contain a hidden message."

        header = np.packbits(flat_pixels[: STEGO_HEADER_BYTES * 8] & 1).tobytes()

        if header[:4] != STEGO_MAGIC:
            return None, "No TrustLens hidden message found in this image."

        salt = header[4:20]
        nonce = header[20:32]
        ciphertext_length = int.from_bytes(header[32:36], "big")
        total_bits = (STEGO_HEADER_BYTES + ciphertext_length) * 8

        if ciphertext_length <= 0 or total_bits > flat_pixels.size:
            return None, "Hidden data is corrupted or invalid."

        all_bytes = np.packbits(flat_pixels[:total_bits] & 1).tobytes()
        ciphertext = all_bytes[STEGO_HEADER_BYTES:]

        key = derive_key(password, salt)
        plaintext = AESGCM(key).decrypt(nonce, ciphertext, None)

        return plaintext.decode("utf-8"), "Hidden message extracted successfully."
    except Exception:
        return None, "Extraction failed. Wrong password, or the image was modified."


def stego_capacity_bytes(file_bytes):
    image = Image.open(io.BytesIO(file_bytes))
    width, height = image.size
    total_bytes = (width * height * 3) // 8
    return max(0, total_bytes - STEGO_HEADER_BYTES - 16)


# ------------------------------
# Reports
# ------------------------------

def build_json_report(scan_result):
    report = {
        "project": APP_TITLE,
        "scan_time": scan_result["scan_time"],
        "file_name": scan_result["file_name"],
        "file_size": scan_result["file_size"],
        "sha256": scan_result["sha256"],
        "perceptual_hash": scan_result["perceptual_hash"],
        "risk_score": scan_result["risk_score"],
        "risk_level": scan_result["risk_level"],
        "findings": scan_result["findings"],
        "disclaimer": (
            "TrustLens Vault provides indicators only. "
            "It does not prove that hidden data exists."
        ),
    }
    return json.dumps(report, indent=4)


def build_csv_report(scan_result):
    buffer = io.StringIO()
    writer = csv.writer(buffer)

    writer.writerow(["Field", "Value"])
    writer.writerow(["File name", scan_result["file_name"]])
    writer.writerow(["SHA-256", scan_result["sha256"]])
    writer.writerow(["Perceptual hash", scan_result["perceptual_hash"]])
    writer.writerow(["Risk score", scan_result["risk_score"]])
    writer.writerow(["Risk level", scan_result["risk_level"]])

    for finding in scan_result["findings"]:
        writer.writerow(["Finding", finding["finding"]])
        writer.writerow(["Evidence", finding["evidence"]])
        writer.writerow(["Explanation", finding["explanation"]])

    writer.writerow(
        ["Disclaimer", "Indicators only. Not proof of hidden data."]
    )
    return buffer.getvalue()


# ------------------------------
# UI tabs
# ------------------------------

def check_file_size(uploaded_file):
    if uploaded_file.size > MAX_FILE_BYTES:
        st.error("File is larger than 25 MB. Please choose a smaller image.")
        return False
    return True


def render_home():
    st.subheader("Welcome to TrustLens Vault")
    st.write(
        """
        TrustLens Vault helps you to:

        - Scan images for integrity and hidden-data indicators.
        - Encrypt private images with a password.
        - Decrypt images and verify they match the original.
        - Hide and reveal an encrypted text message inside a PNG image.
        - Compare two images using cryptographic and perceptual hashes.
        - Keep a local audit history.
        """
    )
    st.info(
        "All scanning, encryption, decryption, and storage happen locally. "
        "Nothing is uploaded to the internet."
    )


def render_scan():
    st.subheader("Scan an image")

    uploaded = st.file_uploader("Upload an image", type=SUPPORTED_TYPES, key="scan_up")

    if uploaded is None or not check_file_size(uploaded):
        return

    result = analyse_image(uploaded.getvalue(), uploaded.name)

    col_one, col_two, col_three = st.columns(3)
    col_one.metric("Risk score", result["risk_score"])
    col_two.metric("Risk level", result["risk_level"])
    col_three.metric("File size", f"{result['file_size'] / 1024:.1f} KB")

    st.write("**SHA-256 hash**")
    st.code(result["sha256"])
    st.write("**Perceptual hash**")
    st.code(result["perceptual_hash"] or "Not available")

    st.subheader("Findings")
    if not result["findings"]:
        st.success("No obvious integrity or steganalysis indicators were found.")
    else:
        for finding in result["findings"]:
            with st.expander(f"{finding['finding']} (+{finding['score']})"):
                st.write(f"**Evidence:** {finding['evidence']}")
                st.write(f"**Explanation:** {finding['explanation']}")

    if result["image"] is not None:
        st.subheader("Image and LSB plane")
        image_col, lsb_col = st.columns(2)
        image_col.image(result["image"], caption="Uploaded image")
        lsb_col.image(
            lsb_plane_image(result["image"]),
            caption="Red-channel LSB plane (random noise can be normal)",
        )

        st.subheader("LSB analysis")
        st.json(result["lsb_analysis"])

    with st.expander("Show metadata"):
        if result["metadata"]:
            st.json(result["metadata"])
        else:
            st.warning("No readable metadata was found.")

    notes = st.text_area("Reviewer notes", key="scan_notes")

    if st.button("Save scan to history"):
        result["user_notes"] = notes
        scan_id = save_scan_record(result)
        st.success(f"Scan saved. ID: {scan_id}")

    st.download_button(
        "Download JSON report",
        data=build_json_report(result),
        file_name="trustlens_report.json",
        mime="application/json",
    )
    st.download_button(
        "Download CSV report",
        data=build_csv_report(result),
        file_name="trustlens_report.csv",
        mime="text/csv",
    )


def render_vault():
    st.subheader("Secure Vault: encrypt an image")
    st.warning(
        "Use a strong password. If you lose it, the encrypted image cannot be recovered."
    )

    uploaded = st.file_uploader(
        "Select an image to encrypt", type=SUPPORTED_TYPES, key="enc_up"
    )
    password = st.text_input("Encryption password", type="password", key="enc_pw")

    if uploaded is not None and password and check_file_size(uploaded):
        file_bytes = uploaded.getvalue()

        try:
            image = Image.open(io.BytesIO(file_bytes))
            image.load()
        except Exception:
            st.error("This file is not a valid image.")
            return

        original_hash = calculate_sha256(file_bytes)
        st.write("**Original SHA-256 hash**")
        st.code(original_hash)

        if st.button("Encrypt image"):
            encrypted_bytes = encrypt_image_bytes(file_bytes, password, original_hash)
            timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
            encrypted_name = f"{Path(uploaded.name).stem}_{timestamp}.tlen"

            with open(VAULT_DIR / encrypted_name, "wb") as encrypted_file:
                encrypted_file.write(encrypted_bytes)

            save_vault_record(
                {
                    "original_file_name": uploaded.name,
                    "encrypted_file_name": encrypted_name,
                    "original_sha256": original_hash,
                    "perceptual_hash": calculate_perceptual_hash(image),
                    "algorithm": ALGORITHM,
                    "kdf": KDF_NAME,
                    "created_at": now_iso(),
                }
            )

            st.session_state["encrypted_result"] = {
                "name": encrypted_name,
                "data": encrypted_bytes,
            }

    result = st.session_state.get("encrypted_result")
    if result:
        st.success(f"Image encrypted. A copy is saved in the vault folder: {result['name']}")
        st.download_button(
            "Download encrypted file",
            data=result["data"],
            file_name=result["name"],
            mime="application/octet-stream",
        )


def render_decrypt():
    st.subheader("Decrypt and verify integrity")

    encrypted_file = st.file_uploader(
        "Select a .tlen file", type=["tlen"], key="dec_up"
    )
    password = st.text_input("Decryption password", type="password", key="dec_pw")

    if encrypted_file is None or not password:
        return

    if st.button("Decrypt and verify"):
        decrypted_bytes, stored_hash, message = decrypt_image_bytes(
            encrypted_file.getvalue(), password
        )

        if decrypted_bytes is None:
            st.error(message)
            return

        st.success(message)

        decrypted_hash = calculate_sha256(decrypted_bytes)

        try:
            st.image(Image.open(io.BytesIO(decrypted_bytes)), caption="Decrypted image")
        except Exception:
            st.warning("Decrypted data could not be previewed as an image.")

        st.write("**Decrypted SHA-256 hash**")
        st.code(decrypted_hash)
        st.write("**Original SHA-256 hash (stored in file)**")
        st.code(stored_hash)

        if decrypted_hash == stored_hash:
            status = "Original image restored. Integrity verified."
            st.success(status)
        else:
            status = "Integrity mismatch detected."
            st.error(status)

        update_vault_after_decryption(encrypted_file.name, status)

        st.download_button(
            "Download decrypted image",
            data=decrypted_bytes,
            file_name="decrypted_image.png",
        )


def render_hide_text():
    st.subheader("Hide and reveal text")
    st.info(
        "Your message is encrypted with AES-GCM and then hidden in the image pixels. "
        "The output is a PNG. Do not convert it to JPG or send it through apps that "
        "recompress images, or the hidden data will be destroyed. "
        "Use only images you own."
    )

    mode = st.radio("Choose action", ["Hide text", "Reveal text"], horizontal=True)

    if mode == "Hide text":
        cover = st.file_uploader(
            "Select a cover image", type=SUPPORTED_TYPES, key="hide_up"
        )
        message = st.text_area("Message to hide", key="hide_msg")
        password = st.text_input("Password", type="password", key="hide_pw")

        if cover is not None and check_file_size(cover):
            try:
                capacity = stego_capacity_bytes(cover.getvalue())
                st.caption(f"Approximate capacity: {capacity} bytes of text.")
            except Exception:
                st.error("This file is not a valid image.")
                return

            if message and password and st.button("Hide message"):
                try:
                    stego_bytes = embed_text_in_image(
                        cover.getvalue(), message, password
                    )
                    st.session_state["stego_result"] = {
                        "name": f"{Path(cover.name).stem}_hidden.png",
                        "data": stego_bytes,
                    }
                except Exception as error:
                    st.error(str(error))

        result = st.session_state.get("stego_result")
        if result:
            st.success("Message hidden successfully.")
            st.image(result["data"], caption="Output image (looks unchanged)")
            st.download_button(
                "Download PNG with hidden message",
                data=result["data"],
                file_name=result["name"],
                mime="image/png",
            )
    else:
        stego = st.file_uploader(
            "Select the PNG with a hidden message", type=["png"], key="reveal_up"
        )
        password = st.text_input("Password", type="password", key="reveal_pw")

        if stego is not None and password and st.button("Reveal message"):
            text, status = extract_text_from_image(stego.getvalue(), password)
            if text is None:
                st.error(status)
            else:
                st.success(status)
                st.text_area("Hidden message", value=text, disabled=True)


def render_compare():
    st.subheader("Compare two images")

    col_one, col_two = st.columns(2)
    first = col_one.file_uploader("First image", type=SUPPORTED_TYPES, key="cmp_one")
    second = col_two.file_uploader("Second image", type=SUPPORTED_TYPES, key="cmp_two")

    if first is None or second is None:
        return

    try:
        first_bytes = first.getvalue()
        second_bytes = second.getvalue()
        first_image = Image.open(io.BytesIO(first_bytes))
        second_image = Image.open(io.BytesIO(second_bytes))
    except Exception:
        st.error("One of the files is not a valid image.")
        return

    col_one.image(first_image)
    col_two.image(second_image)

    first_hash = calculate_sha256(first_bytes)
    second_hash = calculate_sha256(second_bytes)
    distance = hamming_distance(
        calculate_perceptual_hash(first_image),
        calculate_perceptual_hash(second_image),
    )
    similarity = 100 - (distance / 64 * 100)

    if first_hash == second_hash:
        st.success("Files are byte-for-byte identical (same SHA-256).")
    elif distance <= 5:
        st.warning(
            "Files differ at byte level but look visually similar. "
            "They may be recompressed, resized, or lightly edited."
        )
    else:
        st.error("Files differ and look visually different.")

    st.metric("Visual similarity", f"{similarity:.1f}%")
    st.write(f"Perceptual hash distance: {distance} of 64 bits")


def render_history():
    st.subheader("Scan history")
    scans = read_table(
        "SELECT id, file_name, risk_score, risk_level, scan_time FROM scans ORDER BY id DESC"
    )
    if scans.empty:
        st.info("No scans saved yet.")
    else:
        st.dataframe(scans, use_container_width=True)

    st.subheader("Vault history")
    vault = read_table(
        "SELECT id, original_file_name, encrypted_file_name, created_at, "
        "last_integrity_status FROM vault_records ORDER BY id DESC"
    )
    if vault.empty:
        st.info("No encrypted images yet.")
    else:
        st.dataframe(vault, use_container_width=True)


def render_responsible_use():
    st.subheader("Responsible use")
    st.write(
        """
        TrustLens Vault is designed for defensive security, privacy, and
        media-integrity education.

        - Steganalysis results are indicators, not proof.
        - A clean result does not guarantee that an image is safe.
        - Encryption protects confidentiality but does not prove authenticity.
        - Hidden-text features are for learning, watermarking, and demonstrations.
        - Do not use this tool to hide unlawful or harmful material.
        - Use only images you own or synthetic test images.
        - Do not process real personal, confidential, or government documents.
        """
    )


def main():
    st.set_page_config(page_title=APP_TITLE, page_icon="🛡️", layout="wide")
    init_database()

    st.title("🛡️ TrustLens Vault")
    st.caption("Offline image security and integrity auditing system.")

    (
        tab_home,
        tab_scan,
        tab_vault,
        tab_decrypt,
        tab_hide,
        tab_compare,
        tab_history,
        tab_responsible,
    ) = st.tabs(
        [
            "Home",
            "Scan Image",
            "Secure Vault",
            "Decrypt and Verify",
            "Hide and Reveal Text",
            "Compare Images",
            "History",
            "Responsible Use",
        ]
    )

    with tab_home:
        render_home()
    with tab_scan:
        render_scan()
    with tab_vault:
        render_vault()
    with tab_decrypt:
        render_decrypt()
    with tab_hide:
        render_hide_text()
    with tab_compare:
        render_compare()
    with tab_history:
        render_history()
    with tab_responsible:
        render_responsible_use()


if __name__ == "__main__":
    main()
