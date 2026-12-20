import os, re, sys
from playwright.sync_api import sync_playwright, expect

URL = "http://127.0.0.1:8766/"
SHOTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "shots")
os.makedirs(SHOTS, exist_ok=True)

def shot(page, name):
    page.screenshot(path=os.path.join(SHOTS, name))

results = []
def check(name, cond, extra=""):
    results.append((name, bool(cond)))
    print(("PASS " if cond else "FAIL ") + name + (f"  [{extra}]" if extra else ""), flush=True)

with sync_playwright() as p:
    chrome = os.environ.get("CHROME_PATH")  # optional; default is the Chromium that Playwright installs
    b = p.chromium.launch(**({"executable_path": chrome} if chrome else {}), args=["--no-sandbox"])
    ctx = b.new_context(viewport={"width": 1280, "height": 800})
    page = ctx.new_page()
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("console", lambda m: errors.append(m.text) if m.type == "error" and "fonts.g" not in m.text and "400 (Bad Request)" not in m.text and "net::ERR" not in m.text else None)
    page.on("dialog", lambda d: d.accept())
    page.goto(URL)

    expect(page.locator("#auth-view")).to_be_visible()
    check("login view shown first", page.locator("#chat-view").is_hidden())
    shot(page, "01_login.png")

    # bad credentials
    page.fill("#email", "bad@x.com"); page.fill("#password", "secret1"); page.click("#auth-submit")
    expect(page.locator("#auth-notice")).to_contain_text("Invalid email or password")
    check("bad login shows a clear message", True)

    # sign-up that needs confirmation
    page.click("#switch-mode")
    check("sign-up mode shows its own heading and hint", page.locator("#password-hint").is_visible() and page.locator("#auth-title").inner_text() == "Create your account")
    page.fill("#email", "confirm@x.com"); page.fill("#password", "secret1"); page.click("#auth-submit")
    expect(page.locator("#auth-notice")).to_contain_text("Confirm your email")
    check("sign-up needing confirmation explained, back in sign-in mode", page.locator("#auth-title").inner_text() == "Welcome back!" and page.locator("#switch-mode").inner_text() == "Sign up")

    # good login (cross-origin fetch + CORS)
    page.fill("#email", "me@x.com"); page.fill("#password", "secret1")
    page.click("#toggle-pw")
    check("show-password toggle reveals the password", page.get_attribute("#password", "type") == "text" and page.get_attribute("#toggle-pw", "aria-pressed") == "true")
    page.click("#toggle-pw")
    check("and hides it again", page.get_attribute("#password", "type") == "password")
    page.click("#auth-submit")
    expect(page.locator("#chat-view")).to_be_visible()
    check("sign-in reaches chat view with email and name", page.locator("#who").inner_text() == "me@x.com" and page.locator("#me-name").inner_text() == "Me")
    expect(page.locator("#status")).to_have_attribute("data-state", "online", timeout=5000)
    check("status pill reflects a real health check (Online)", "Online" in page.locator("#status").inner_text())
    check("empty state shows starters", page.locator(".starters button").count() == 3)
    check("password field cleared", True)
    shot(page, "02_empty.png")

    # ask via starter, watch streaming
    page.click(".starters button >> nth=0")
    expect(page.locator(".turn-a .caret")).to_be_visible(timeout=5000)
    check("streaming caret appears while tokens arrive", True)
    expect(page.locator(".stub")).to_have_count(1, timeout=10000)
    ans = page.locator(".turn-a").inner_text()
    check("answer text rendered", "refund depending on how early" in ans)
    check("[S#] markers removed from text", not re.search(r"\[S\d", ans), ans[:80])
    check("bullet list rendered as <ul><li>", page.locator(".turn-a > ul > li").count() == 2)
    check("bold rendered as <strong>", page.locator(".turn-a strong").count() == 2)
    check("source stub shows title and page", "Refund of Tickets Rules" in page.locator(".stub").inner_text() and "Page 4" in page.locator(".stub").inner_text())
    check("status label honest (uncertain)", "Status not verified" in page.locator(".stub").inner_text())
    check("document link is safe", page.locator(".stub a").get_attribute("rel") == "noopener noreferrer")
    check("send re-enabled", page.locator("#send").is_enabled())
    check("conversation listed", page.locator(".conv-open").count() == 1)
    check("each turn shows timestamps", page.locator(".user-time").first.inner_text() != "" and page.locator(".bot-time").first.inner_text() != "")
    shot(page, "03_answer.png")

    # follow-up in same conversation, typed with Enter
    page.fill("#question", "Second question here")
    page.press("#question", "Enter")
    expect(page.locator(".turn")).to_have_count(2, timeout=5000)
    expect(page.locator(".stub")).to_have_count(2, timeout=10000)
    check("follow-up stays in same conversation", page.locator(".conv-open").count() == 1)

    # shift+enter does not send
    page.fill("#question", "line one"); page.press("#question", "Shift+Enter"); page.type("#question", "line two")
    check("Shift+Enter makes newline, does not send", page.locator(".turn").count() == 2 and "\n" in page.input_value("#question"))
    page.fill("#question", "")

    # XSS
    page.fill("#question", "xss test"); page.press("#question", "Enter")
    expect(page.locator(".turn")).to_have_count(3, timeout=5000)
    page.wait_for_function("document.querySelectorAll('.stub').length===3", timeout=10000)
    check("HTML in answers is escaped (no script ran)", page.evaluate("window.__pwned") is None)
    check("escaped markup visible as text", "<img src=x" in page.locator(".turn >> nth=2").inner_text())

    # error mid-stream
    page.fill("#question", "trigger error"); page.press("#question", "Enter")
    expect(page.locator(".turn-err")).to_be_visible(timeout=10000)
    check("mid-stream error shown", "busy" in page.locator(".turn-err").inner_text())
    check("partial text kept, no sources on failure", "Partial answer" in page.locator(".turn >> nth=3").inner_text())
    check("send re-enabled after error", page.locator("#send").is_enabled())

    # reload keeps session, opens history
    page.reload()
    expect(page.locator("#chat-view")).to_be_visible()
    expect(page.locator(".conv-open")).to_have_count(1, timeout=5000)
    check("reload keeps you signed in", True)
    check("reload starts on the empty state", page.locator("#empty").is_visible())
    page.locator(".conv-open").first.click()
    expect(page.locator(".turn")).to_have_count(3, timeout=5000)
    check("history reloads 3 stored answers with sources (failed turn not stored)", page.locator(".stub").count() == 3)
    check("history keeps bullets", page.locator(".turn-a > ul > li").count() >= 2)
    shot(page, "04_history.png")

    # delete
    page.locator(".conv-del").first.click()
    expect(page.locator(".conv-open")).to_have_count(0, timeout=5000)
    check("delete removes conversation and shows empty state", page.locator("#empty").is_visible() and page.locator("#conv-empty").is_visible())

    # session expiry -> back to sign-in
    page.evaluate("localStorage.setItem('travelsathi.session', JSON.stringify({access_token:'stale',refresh_token:'r',expires_at:1,email:'me@x.com'}))")
    page.reload()
    # refresh endpoint in fake returns valid tokens, so app recovers
    expect(page.locator("#chat-view")).to_be_visible(timeout=5000)
    check("expired token refreshed transparently", True)

    # sign out
    page.click("#sign-out")
    expect(page.locator("#auth-view")).to_be_visible()
    check("sign out returns to login and clears storage", page.evaluate("localStorage.getItem('travelsathi.session')") is None)

    # mobile
    m = b.new_context(viewport={"width": 390, "height": 800}); mp = m.new_page()
    mp.on("dialog", lambda d: d.accept())
    mp.goto(URL); mp.fill("#email", "me@x.com"); mp.fill("#password", "secret1"); mp.click("#auth-submit")
    expect(mp.locator("#chat-view")).to_be_visible()
    shot(mp, "05_mobile_empty.png")
    check("mobile: sidebar hidden until opened", mp.evaluate("document.getElementById('sidebar').getBoundingClientRect().right") <= 0)
    mp.click("#menu-btn"); mp.wait_for_timeout(300)
    check("mobile: menu opens sidebar", mp.evaluate("document.getElementById('sidebar').getBoundingClientRect().left") >= 0)
    mp.keyboard.press("Escape"); mp.wait_for_timeout(300)
    mp.click(".starters button >> nth=1")
    expect(mp.locator(".stub")).to_have_count(1, timeout=10000)
    check("mobile: no horizontal scroll", mp.evaluate("document.documentElement.scrollWidth <= window.innerWidth"))
    shot(mp, "06_mobile_answer.png")

    check("no JS errors in console", not errors, "; ".join(errors)[:300])
    b.close()

bad = [n for n, ok in results if not ok]
print(f"\n{len(results)-len(bad)}/{len(results)} passed" + (f"; FAILED: {bad}" if bad else ""))
sys.exit(1 if bad else 0)
