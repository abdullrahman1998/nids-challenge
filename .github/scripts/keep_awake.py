"""Open the Streamlit demo in a real browser; if it is asleep, click the wake-up button."""
from playwright.sync_api import sync_playwright

URL = "https://super-intrusion-detector.streamlit.app/"
WAKE = "Yes, get this app back up"

with sync_playwright() as p:
    browser = p.chromium.launch()
    page = browser.new_page()
    page.goto(URL, wait_until="domcontentloaded", timeout=120_000)
    page.wait_for_timeout(20_000)  # let the page (and any iframe) finish loading

    clicked = False
    for frame in page.frames:
        button = frame.get_by_role("button", name=WAKE)
        if button.count():
            button.first.click()
            clicked = True
            break

    if clicked:
        print("App was asleep: wake-up button clicked, waiting for it to boot...")
        page.wait_for_timeout(90_000)
    else:
        print("App is awake (no wake-up button found).")
    browser.close()
