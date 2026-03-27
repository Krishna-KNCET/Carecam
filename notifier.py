import os
import requests
from requests.auth import HTTPBasicAuth
from plyer import notification
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# ---- Desktop notification ----
def desktop_notify(title, message):
    try:
        notification.notify(
            title=title,
            message=message,
            timeout=5
        )
    except Exception as e:
        print("⚠ Desktop notification failed:", e)


# ---- Upload image to Imgur ----
def upload_to_imgur(image_path):
    client_id = os.getenv("IMGUR_CLIENT_ID")

    if not client_id:
        print("⚠ No IMGUR_CLIENT_ID found in .env — skipping upload.")
        return None

    url = "https://api.imgur.com/3/upload"
    headers = {"Authorization": f"Client-ID {client_id}"}

    try:
        with open(image_path, "rb") as f:
            resp = requests.post(url, headers=headers, files={"image": f})

        if resp.status_code == 200:
            return resp.json()["data"]["link"]
        else:
            print("⚠ Imgur upload failed:", resp.text)
            return None

    except Exception as e:
        print("⚠ Imgur error:", e)
        return None


# ---- Send WhatsApp Alert (Twilio API) ----
def send_whatsapp_alert(message, media_path=None):
    account_sid = os.getenv("TWILIO_ACCOUNT_SID")
    auth_token = os.getenv("TWILIO_AUTH_TOKEN")
    from_whatsapp = os.getenv("TWILIO_FROM")
    to_whatsapp = os.getenv("TWILIO_TO")

    # Validate config
    if not all([account_sid, auth_token, from_whatsapp, to_whatsapp]):
        raise RuntimeError("⚠ Missing Twilio credentials in .env file")

    # Upload image if exists
    media_url = None
    if media_path:
        media_url = upload_to_imgur(media_path)

    url = f"https://api.twilio.com/2010-04-01/Accounts/{account_sid}/Messages.json"

    data = {
        "From": from_whatsapp,
        "To": to_whatsapp,
        "Body": message
    }

    if media_url:
        data["MediaUrl"] = media_url

    try:
        resp = requests.post(
            url,
            data=data,
            auth=HTTPBasicAuth(account_sid, auth_token)
        )

        if resp.status_code not in (200, 201):
            raise RuntimeError(f"HTTP Error: {resp.text}")

        print("✅ WhatsApp alert sent.")

    except Exception as e:
        print("⚠ WhatsApp alert failed:", e)