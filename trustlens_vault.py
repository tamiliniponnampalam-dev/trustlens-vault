"""
TrustLens Vault — Offline Image Security & Integrity Auditor

Features:
- Image integrity scanning
- SHA-256 and perceptual hashing
- Metadata analysis
- Rule-based LSB/entropy steganalysis indicators
- Password-based AES-256-GCM encryption and decryption
- Decryption integrity verification
- SQLite scan/vault history
- JSON and CSV report export

Run:
    pip install streamlit pillow cryptography numpy pandas
    streamlit run trustlens_vault.py
"""

import base64
import csv
import hashlib
import io
import json
import os
import sqlite3
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ExifTags
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

APP_TITLE = "TrustLens Vault"
DB_PATH = "trustlens_vault.db"
REPORT_DIR = Path("reports")
REPORT_DIR.mkdir(exist_ok=True)

SUPPORTED_IMAGE_TYPES = ["png", "jpg", "jpeg", "bmp", "webp"]


# -----------------------------
# Database
# -----------------------------

def init_db():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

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
            salt TEXT,
            nonce TEXT,
            algorithm TEXT,
            kdf TEXT,
            created_at TEXT,
            last_decrypted_at TEXT,
            last_integrity_status TEXT
        )
        """
    )

    conn.commit()
    conn.close()


def save_scan(record):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute(
        """
        INSERT INTO scans
        (file_name, file_size, sha256, perceptual_hash, risk_score, risk_level, findings, scan_time, user_notes)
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
            record.get("user_notes", ""),
        ),
    )
    conn.commit()
    scan_id = cursor.lastrowid
    conn.close()
    return scan_id


def save_vault_record(record):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute(
        """
        INSERT INTO vault_records
        (original_file_name, encrypted_file_name, original_sha256, perceptual_hash,
         salt, nonce, algorithm, kdf, created_at, last_decrypted_at, last_integrity_status)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            record["original_file_name"],
            record["encrypted_file_name"],
            record["original_sha256"],
            record["perceptual_hash"],
            record["salt"],
            record["nonce"],
            record["algorithm"],
            record["kdf"],
            record["created_at"],
            record.get("last_decrypted_at", ""),
            record.get("last_integrity_status", ""),
        ),
    )
    conn.commit()
    vault_id = cursor.lastrowid
    conn.close()
    return vault_id


def update_vault_decryption(vault_id, integrity_status):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute(
        """
        UPDATE vault_records
        SET last_decrypted_at = ?, last_integrity_status = ?
        WHERE id = ?
        """,
        (datetime.utcnow().isoformat(), integrity_status, vault_id),
    )
    conn.commit()
    conn.close()


def get_history():
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query("SELECT * FROM scans ORDER BY id DESC", conn)
    conn.close()
    return df


def get_vault_history():
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query("SELECT * FROM vault_records ORDER BY id DESC", conn)
    conn.close()
    return df


# -----------------------------
# Hashing and image analysis
# -----------------------------

def calculate_sha256(file_bytes):
    return hashlib.sha256(file_bytes).hexdigest()


def calculate_perceptual_hash(image, hash_size=8):
    """
    Simple average-hash perceptual hash.
    This detects visually similar images after resizing or recompression.
    """
    gray = image.convert("L").resize((hash_size, hash_size), Image.Resampling.LANCZOS)
    pixels = np.array(gray, dtype=np.float64)
    average = pixels.mean()
    bits = pixels > average
    return "".join("1" if value else "0" for value in bits.flatten())


def hamming_distance(hash_a, hash_b):
    if len(hash_a) != len(hash_b):
        return 999
    return sum(a != b for a, b in zip(hash_a, hash_b))


def calculate_entropy(array):
    values, counts = np.unique(array, return_counts=True)
    probabilities = counts / counts.sum()
    return float(-np.sum(probabilities * np.log2(probabilities)))


def analyse_lsb(image):
    """
    Rule-based LSB randomness indicator.
    This is not proof of hidden data; it is only an indicator.
    """
    image = image.convert("RGB")
    array = np.array(image)

    lsb_red = array[:, :, 0] & 1
    lsb_green = array[:, :, 1] & 1
    lsb_blue = array[:, :, 2] & 1

    lsb_combined = np.concatenate(
        [lsb_red.flatten(), lsb_green.flatten(), lsb_blue.flatten()]
    )

    entropy = calculate_entropy(lsb_combined)
    ones_ratio = float(lsb_combined.mean())

    # A perfectly random LSB plane has entropy close to 1.0.
    # Natural images can also have high LSB entropy, so this is only an indicator.
    lsb_score = 0
    if entropy > 0.995:
        lsb_score += 20
    elif entropy > 0.985:
        lsb_score += 10

    if 0.48 <= ones_ratio <= 0.52:
        lsb_score += 5

    return {
        "lsb_entropy": round(entropy, 6),
        "lsb_ones_ratio": round(ones_ratio, 6),
        "lsb_indicator_score": lsb_score,
        "explanation": (
            "LSB entropy is unusually high. This can occur in normal photos, "
            "but it may also indicate hidden data. Treat this as an indicator, not proof."
            if lsb_score > 0
            else "LSB statistics do not show an obvious anomaly."
        ),
    }


def extract_metadata(image):
    metadata = {}
    try:
        exif = image.getexif()
        for tag_id, value in exif.items():
            tag = ExifTags.TAGS.get(tag_id, tag_id)
            metadata[str(tag)] = str(value)
    except Exception:
        metadata["error"] = "Metadata could not be read."

    return metadata


def analyse_metadata(metadata, file_name):
    findings = []
    score = 0

    if not metadata or metadata.get("error"):
        findings.append(
            {
                "finding": "Metadata missing or unreadable",
                "evidence": "No usable EXIF metadata was found.",
                "score": 10,
                "explanation": "Missing metadata is common after editing or sharing, but it reduces traceability.",
            }
        )
        score += 10

    software_fields = ["Software", "ProcessingSoftware", "Artist", "Creator"]
    found_software = [field for field in software_fields if field in metadata]

    if found_software:
        findings.append(
            {
                "finding": "Editing or authoring software detected",
                "evidence": ", ".join(found_software),
                "score": 10,
                "explanation": "The image contains software-related metadata. This does not prove manipulation.",
            }
        )
        score += 10

    return findings, score


def analyse_image(file_bytes, file_name):
    try:
        image = Image.open(io.BytesIO(file_bytes))
        image.load()
    except Exception as error:
        return {
            "file_name": file_name,
            "error": f"Unable to read image: {error}",
            "risk_score": 100,
            "risk_level": "High",
            "findings": [],
        }

    sha256 = calculate_sha256(file_bytes)
    perceptual_hash = calculate_perceptual_hash(image)

    metadata = extract_metadata(image)
    metadata_findings, metadata_score = analyse_metadata(metadata, file_name)
    lsb_result = analyse_lsb(image)

    findings = []
    findings.extend(metadata_findings)

    if lsb_result["lsb_indicator_score"] > 0:
        findings.append(
            {
                "finding": "Unusual LSB statistics",
                "evidence": f"LSB entropy: {lsb_result['lsb_entropy']}; ones ratio: {lsb_result['lsb_ones_ratio']}",
                "score": lsb_result["lsb_indicator_score"],
                "explanation": lsb_result["explanation"],
            }
        )

    risk_score = min(100, metadata_score + lsb_result["lsb_indicator_score"])

    if risk_score <= 24:
        risk_level = "Low"
    elif risk_score <= 59:
        risk_level = "Medium"
    else:
        risk_level = "High"

    return {
        "file_name": file_name,
        "file_size": len(file_bytes),
        "sha256": sha256,
        "perceptual_hash": perceptual_hash,
        "metadata": metadata,
        "lsb_analysis": lsb_result,
        "findings": findings,
        "risk_score": risk_score,
        "risk_level": risk_level,
        "scan_time": datetime.utcnow().isoformat(),
        "user_notes": "",
    }


# -----------------------------
# Encryption and decryption
# -----------------------------

KDF_ITERATIONS = 390_000
ALGORITHM = "AES-256-GCM"
KDF_NAME = "PBKDF2-HMAC-SHA256"


def derive_key(password, salt):
    kdf = PBKDF2HMAC(
        algorithm=hashes.SHA256(),
        length=32,
        salt=salt,
        iterations=KDF_ITERATIONS,
    )
    return kdf.derive(password.encode("utf-8"))


def encrypt_image(file_bytes, password):
    salt = os.urandom(16)
    nonce = os.urandom(12)
    key = derive_key(password, salt)

    aesgcm = AESGCM(key)
    ciphertext = aesgcm.encrypt(nonce, file_bytes, None)

    envelope = {
        "version": 1,
        "algorithm": ALGORITHM,
        "kdf": KDF_NAME,
        "kdf_iterations": KDF_ITERATIONS,
        "salt": base64.b64encode(salt).decode(),
        "nonce": base64.b64encode(nonce).decode(),
        "ciphertext": base64.b64encode(ciphertext).decode(),
        "created_at": datetime.utcnow().isoformat(),
    }

    return json.dumps(envelope).encode("utf-8"), salt, nonce


def decrypt_image(encrypted_bytes, password):
    try:
        envelope = json.loads(encrypted_bytes.decode("utf-8"))
    except Exception:
        return None, "Invalid TrustLens Vault file format."

    try:
        salt = base64.b64decode(envelope["salt"])
        nonce = base64.b64decode(envelope["nonce"])
        ciphertext = base64.b64decode(envelope["ciphertext"])
        key = derive_key(password, salt)

        aesgcm = AESGCM(key)
        plaintext = aesgcm.decrypt(nonce, ciphertext, None)
        return plaintext, "Decryption successful."
    except Exception:
        return None, "Decryption failed. Incorrect password or corrupted encrypted file."


# -----------------------------
# Reports
# -----------------------------

def create_json_report(scan_result):
    timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    file_path = REPORT_DIR / f"trustlens_report_{timestamp}.json"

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
        "disclaimer": "TrustLens Vault provides indicators only. It does not prove that hidden data exists.",
    }

    with open(file_path, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    return file_path


def create_csv_report(scan_result):
    timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    file_path = REPORT_DIR / f"trustlens_report_{timestamp}.csv"

    with open(file_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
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
            [
                "Disclaimer",
                "TrustLens Vault provides indicators only. It does not prove that hidden data exists.",
            ]
        )

    return file_path


# -----------------------------
# Streamlit UI
# -----------------------------

def main():
    st.set_page_config(page_title=APP_TITLE, page_icon="🛡️", layout="wide")
    init_db()

    st.title("🛡️ TrustLens Vault")
    st.caption(
        "Offline image integrity scanner and secure image vault. "
        "All processing happens locally on your computer."
    )

    tabs = st.tabs(
        [
            "Home",
            "Scan Image",
            "Secure Vault",
            "Decrypt & Verify",
            "History",
            "Responsible Use",
        ]
    )

    with tabs[0]:
        st.subheader("What TrustLens Vault does")
        st.write(
            """
            TrustLens Vault helps you:
            - Scan images for integrity and hidden-data indicators.
            - Encrypt private images with a password.
            - Decrypt images later and verify they match the original.
            - Maintain a local audit history.
            """
        )

        st.info(
            "TrustLens Vault does not upload files to the internet. "
            "All scanning, encryption, decryption, and storage remain local."
        )

    with tabs[1]:
        st.subheader("Scan an image")

        uploaded_file = st.file_uploader(
            "Upload an image",
            type=SUPPORTED_IMAGE_TYPES,
        )

        if uploaded_file is not None:
            file_bytes = uploaded_file.getvalue()

            with st.spinner("Scanning image locally..."):
                result = analyse_image(file_bytes, uploaded_file.name)

            st.success("Scan complete.")

            col1, col2, col3 = st.columns(3)
            col1.metric("Risk score", result["risk_score"])
            col2.metric("Risk level", result["risk_level"])
            col3.metric("File size", f"{result['file_size'] / 1024:.2f} KB")

            st.write("**SHA-256**")
            st.code(result["sha256"])

            st.write("**Perceptual hash**")
            st.code(result["perceptual_hash"])

            st.subheader("Findings")

            if not result["findings"]:
                st.success("No obvious integrity or steganalysis indicators were found.")
            else:
                for finding in result["findings"]:
                    with st.expander(finding["finding"]):
                        st.write(f"**Evidence:** {finding['evidence']}")
                        st.write(f"**Explanation:** {finding['explanation']}")
                        st.write(f"**Risk contribution:** {finding['score']}")

            st.subheader("LSB analysis")
            st.json(result["lsb_analysis"])

            st.subheader("Metadata")
            if result["metadata"]:
                st.json(result["metadata"])
            else:
                st.warning("No readable metadata was found.")

            notes = st.text_area("Add reviewer notes")

            if st.button("Save scan to local history"):
                result["user_notes"] = notes
                scan_id = save_scan(result)
                st.success(f"Scan saved with ID {scan_id}.")

            col1, col2 = st.columns(2)

            with col1:
                if st.button("Export JSON report"):
                    path = create_json_report(result)
                    st.success(f"Report saved: {path}")

            with col2:
                if st.button("Export CSV report"):
                    path = create_csv_report(result)
                    st.success(f"Report saved: {path}")

    with tabs[2]:
        st.subheader("Secure Vault — encrypt an image")

        st.warning(
            "Use a strong, unique password. If you lose it, the encrypted image cannot be recovered."
        )

        encrypt_file = st.file_uploader(
            "Select an image to encrypt",
            type=SUPPORTED_IMAGE_TYPES,
            key="encrypt_upload",
        )

        password = st.text_input(
            "Encryption password",
            type="password",
            help="This password is never stored.",
        )

        if encrypt_file is not None and password:
            file_bytes = encrypt_file.getvalue()
            original_hash = calculate_sha256(file_bytes)
            image = Image.open(io.BytesIO(file_bytes))
            perceptual_hash = calculate_perceptual_hash(image)

            st.write("**Original SHA-256**")
            st.code(original_hash)

            if st.button("Encrypt and create vault record"):
                encrypted_bytes, salt, nonce = encrypt_image(file_bytes, password)

                encrypted_name = (
                    Path(encrypt_file.name).stem + "_" +
                    datetime.utcnow().strftime("%Y%m%d_%H%M%S") + ".tlen"
                )

                encrypted_path = REPORT_DIR / encrypted_name

                with open(encrypted_path, "wb") as file:
                    file.write(encrypted_bytes)

                vault_record = {
                    "original_file_name": encrypt_file.name,
                    "encrypted_file_name": encrypted_name,
                    "original_sha256": original_hash,
                    "perceptual_hash": perceptual_hash,
                    "salt": base64.b64encode(salt).decode(),
                    "nonce": base64.b64encode(nonce).decode(),
                    "algorithm": ALGORITHM,
                    "kdf": KDF_NAME,
                    "created_at": datetime.utcnow().isoformat(),
                }

                vault_id = save_vault_record(vault_record)

                st.success("Image encrypted successfully.")
                st.write(f"**Encrypted file:** `{encrypted_path}`")
                st.write(f"**Vault record ID:** {vault_id}")

                st.download_button(
                    "Download encrypted file",
                    data=encrypted_bytes,
                    file_name=encrypted_name,
                    mime="application/octet-stream",
                )

    with tabs[3]:
        st.subheader("Decrypt and verify integrity")

        encrypted_file = st.file_uploader(
            "Select a TrustLens Vault encrypted file",
            type=["tlen"],
            key="decrypt_upload",
        )

        decrypt_password = st.text_input(
            "Decryption password",
            type="password",
            key="decrypt_password",
        )

        if encrypted_file is not None and decrypt_password:
            encrypted_bytes = encrypted_file.getvalue()

            if st.button("Decrypt and verify"):
                decrypted_bytes, message = decrypt_image(encrypted_bytes, decrypt_password)

                if decrypted_bytes is None:
                    st.error(message)
                else:
                    try:
                        decrypted_image = Image.open(io.BytesIO(decrypted_bytes))
                        st.success(message)

                        decrypted_hash = calculate_sha256(decrypted_bytes)

                        st.write("**Decrypted image**")
                        st.image(decrypted_image)

                        st.write("**Decrypted SHA-256**")
                        st.code(decrypted_hash)

                        conn = sqlite3.connect(DB_PATH)
                        cursor = conn.cursor()
                        cursor.execute(
                            "SELECT id, original_sha256 FROM vault_records WHERE encrypted_file_name = ?",
                            (encrypted_file.name,),
                        )
                        record = cursor.fetchone()
                        conn.close()

                        if record:
                            vault_id, original_hash = record

                            if decrypted_hash == original_hash:
                                integrity_status = "Original image restored successfully."
                                st.success(integrity_status)
                            else:
                                integrity_status = "Integrity mismatch detected."
                                st.error(integrity_status)

                            update_vault_decryption(vault_id, integrity_status)
                        else:
                            st.warning(
                                "Decryption succeeded, but no matching vault record was found locally."
                            )

                    except Exception:
                        st.error(
                            "Decryption completed, but the recovered data is not a valid image."
                        )

    with tabs[4]:
        st.subheader("Scan history")

        history = get_history()

        if history.empty:
            st.info("No scans saved yet.")
        else:
            st.dataframe(
                history[
                    [
                        "id",
                        "file_name",
                        "risk_score",
                        "risk_level",
                        "scan_time",
                    ]
                ]
            )

        st.subheader("Vault history")

        vault_history = get_vault_history()

        if vault_history.empty:
            st.info("No encrypted images saved yet.")
        else:
            st.dataframe(
                vault_history[
                    [
                        "id",
                        "original_file_name",
                        "encrypted_file_name",
                        "created_at",
                        "last_integrity_status",
                    ]
                ]
            )

    with tabs[5]:
        st.subheader("Responsible use")

        st.write(
            """
            TrustLens Vault is designed for defensive security, privacy, and media-integrity education.

            Important limitations:
            - Steganalysis results are indicators, not proof.
            - A clean result does not guarantee that a file is safe.
            - Encryption protects confidentiality but does not prove authenticity.
            - Do not use this tool to hide unlawful, harmful, or confidential material.
            - Use only images you own or synthetic test images.
            - Do not upload real personal, confidential, or government documents.
            """
        )


if __name__ == "__main__":
    main()