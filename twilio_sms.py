from twilio.rest import Client


def send_sms(message, settings=None):
    """Send an SMS using settings passed by the app (or Streamlit secrets)."""
    try:
        if settings is None:
            import streamlit as st
            settings = st.secrets

        sid = settings["TWILIO_ACCOUNT_SID"]
        token = settings["TWILIO_AUTH_TOKEN"]
        from_number = settings["TWILIO_FROM_NUMBER"]
        to_number = settings["ALERT_TO_NUMBER"]
        dry_run = settings.get("DRY_RUN", True)

        if dry_run:
            print("DRY RUN - SMS NOT SENT", flush=True)
            print(message, flush=True)
            return False

        client = Client(sid, token)
        result = client.messages.create(body=message, from_=from_number, to=to_number)
        print(f"SMS submitted. SID: {result.sid} | Status: {result.status}", flush=True)
        return True

    except Exception as error:
        print(f"SMS ERROR: {error}", flush=True)
        return False
