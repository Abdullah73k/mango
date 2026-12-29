#!/usr/bin/env bash
# Set up an isolated, zero-prompt local code-signing keychain for Mango.app.
# Gives every local rebuild a permanent 10-year Designated Requirement so macOS
# Screen Recording (TCC) permissions NEVER break across rebuilds and NEVER
# trigger Keychain password popups.
set -euo pipefail

KC_DIR="$HOME/Library/Keychains"
KC="$KC_DIR/mango-signing.keychain-db"
CFG_DIR="$HOME/.config/mango"
PASS_FILE="$CFG_DIR/signing-keychain-pass"
SHA1_FILE="$CFG_DIR/signing-cert-sha1"
CERT_CN="Mango Local Signing"

mkdir -p "$KC_DIR" "$CFG_DIR"
chmod 700 "$CFG_DIR"

# Idempotent: if already set up and identity is readable, reuse it!
if [ -f "$KC" ] && [ -f "$PASS_FILE" ] && [ -f "$SHA1_FILE" ]; then
  PASS="$(cat "$PASS_FILE")"
  SHA1="$(cat "$SHA1_FILE")"
  if security unlock-keychain -p "$PASS" "$KC" >/dev/null 2>&1 \
     && security find-identity -p codesigning "$KC" 2>/dev/null | grep -qi "$SHA1"; then
    echo "Local Mango signing keychain already ready (SHA-1: $SHA1)"
    exit 0
  fi
fi

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

if [ ! -f "$PASS_FILE" ]; then
  /usr/bin/openssl rand -hex 24 > "$PASS_FILE"
  chmod 600 "$PASS_FILE"
fi
PASS="$(cat "$PASS_FILE")"

cat > "$TMP/openssl.cnf" <<EOF
[req]
distinguished_name = dn
x509_extensions = v3_codesign
prompt = no

[dn]
CN = $CERT_CN

[v3_codesign]
basicConstraints = critical,CA:false
keyUsage = critical,digitalSignature
extendedKeyUsage = critical,codeSigning
EOF

# Always use system LibreSSL (/usr/bin/openssl) for macOS PKCS#12 compatibility
/usr/bin/openssl req -x509 -newkey rsa:2048 -nodes -days 3650 \
  -config "$TMP/openssl.cnf" \
  -keyout "$TMP/key.pem" -out "$TMP/cert.pem" 2>/dev/null

/usr/bin/openssl pkcs12 -export \
  -inkey "$TMP/key.pem" -in "$TMP/cert.pem" \
  -name "$CERT_CN" \
  -passout "pass:$PASS" \
  -out "$TMP/identity.p12"

rm -f "$KC"
security create-keychain -p "$PASS" "$KC"
security set-keychain-settings "$KC"
security unlock-keychain -p "$PASS" "$KC"

security import "$TMP/identity.p12" -k "$KC" -f pkcs12 -P "$PASS" \
  -T /usr/bin/codesign -T /usr/bin/security >/dev/null

# Grant headless codesign access without Keychain GUI prompts
security set-key-partition-list -S apple-tool:,apple:,codesign: -s -k "$PASS" "$KC" >/dev/null

# Append to user keychain search list (preserving login.keychain-db!)
EXISTING=()
while IFS= read -r line; do
  line="${line#"${line%%[![:space:]]*}"}"
  line="${line%\"}"
  line="${line#\"}"
  if [ -n "$line" ] && [ "$line" != "$KC" ]; then
    EXISTING+=("$line")
  fi
done < <(security list-keychains -d user)
security list-keychains -d user -s ${EXISTING[@]+"${EXISTING[@]}"} "$KC"

CERT_SHA1="$(/usr/bin/openssl x509 -in "$TMP/cert.pem" -noout -fingerprint -sha1 \
  | sed 's/.*=//;s/://g')"
echo "$CERT_SHA1" > "$SHA1_FILE"
chmod 600 "$SHA1_FILE"

echo "Created zero-prompt Mango signing keychain (SHA-1: $CERT_SHA1)"
