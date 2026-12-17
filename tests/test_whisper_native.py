"""Whisper engine (Atticus.swift `// MARK: Whisper` section) compiled alone against a scratch ATTICUS_DIR."""
import functools
import hashlib
import json
import http.server
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

from tests import run_swift

ROOT = Path(__file__).resolve().parents[1]
TURBO = Path(os.environ.get("ATTICUS_WHISPER_TURBO", "~/Library/Application Support/whisper-models/ggml-large-v3-turbo-q5_0.bin")).expanduser()


def engine():
    source = (ROOT / "Atticus.swift").read_text()
    prefs = source[source.index("enum Prefs"):source.index("func applySharing(")]
    whisper = source[source.index("// MARK: Whisper"):source.index("// MARK: end Whisper")]
    return "import Cocoa\nimport AVFoundation\nimport CryptoKit\nlet controlKey = 1, optionKey = 2\n" + prefs + whisper + '\nWhisper.vadBase = "http://127.0.0.1:9/"\n'


@unittest.skipUnless(sys.platform == "darwin", "macOS Swift regression")
class WhisperNativeTests(unittest.TestCase):
    def scratch(self):
        root = tempfile.mkdtemp(prefix="atticus-whisper-"); self.addCleanup(shutil.rmtree, root, True)
        p = patch.dict(os.environ, {"ATTICUS_DIR": root}); p.start(); self.addCleanup(p.stop)
        return Path(root)

    def test_wav_audio_and_catalog(self):
        self.scratch()
        run_swift(self, engine() + """
let w = Whisper.wav([0, 1, -1, 0.5])
precondition(w.count == 44 + 8)
precondition(String(decoding: w.prefix(4), as: UTF8.self) == "RIFF" && String(decoding: w[8..<16], as: UTF8.self) == "WAVEfmt ")
precondition(Array(w[4..<8]) == [44, 0, 0, 0])               // 36 + data bytes
precondition(Array(w[22..<28]) == [1, 0, 0x80, 0x3e, 0, 0])   // mono, 16000 Hz
precondition(Array(w[34..<36]) == [16, 0] && String(decoding: w[36..<40], as: UTF8.self) == "data" && Array(w[40..<44]) == [8, 0, 0, 0])
precondition(Array(w[44...]) == [0, 0, 0xff, 0x7f, 0x01, 0x80, 0xff, 0x3f])
precondition(Whisper.models.map(\\.id) == ["turbo", "large", "small"])
precondition(Whisper.model("large").file == "ggml-large-v3-q5_0.bin" && Whisper.model("nope").id == "turbo" && Whisper.model("").id == "turbo")
precondition(Whisper.dir.hasSuffix("/whisper") && Whisper.freePort()! > 1024 && Whisper.threads >= 1)
let a = WhisperAudio(), f = AVAudioFormat(standardFormatWithSampleRate: 16000, channels: 1)!
let b = AVAudioPCMBuffer(pcmFormat: f, frameCapacity: 8000)!; b.frameLength = 8000
a.append(b); a.append(b)
precondition(a.seconds == 1 && a.snapshot().count == 16000 && a.take().count == 16000 && a.seconds == 0)
let sem = DispatchSemaphore(value: 0)
Task {
    let quiet = try await Whisper.shared.transcribe([Float](repeating: 0.004, count: 32000), prompt: "")   // silence: no server
    let tap = try await Whisper.shared.transcribe([0.5, -0.5], prompt: "")
    precondition(quiet == "" && tap == "")
    sem.signal()
}
sem.wait()
print("ok")
""")

    def test_confirmation_and_context(self):
        self.scratch()
        source = (ROOT / "Atticus.swift").read_text()
        hints = source[source.index("    static func uniqueHints("):source.index("    var releasePending")]
        run_swift(self, engine() + "enum Context {\n" + hints + "}\n" + """
let dictionary = ["US", "us", "Red  Moon"]
precondition(Context.uniqueHints(["US", "red moon", "  Blue   Sky", "blue sky", "", "Moon", "Rain"], dictionary: dictionary, limit: 2) == ["US", "us", "Red  Moon", "Blue Sky", "Moon"])
func finalText(_ result: String, _ live: String, earlier: Bool = false, audio: [Float] = [0.5]) -> String? {
    Whisper.finalText(result, live: live, prompt: "Blue, Sky", earlier: earlier, pcm: audio)
}
precondition(finalText("", "") == nil)
precondition(finalText("", "go left") == "go left")
precondition(finalText("", "", earlier: true) == nil)
precondition(finalText("", "", earlier: true, audio: []) == "")
precondition(finalText("Blue, Sky", "") == nil)
precondition(finalText("Blue, Sky", "go left") == "go left")
precondition(finalText("go", "go left") == "go left")
precondition(finalText("Blue", "") == "Blue")
precondition(finalText("go right", "go left") == "go right")
""")

    def test_server_restart_and_failed_response(self):
        root = self.scratch()
        (root / "whisper").mkdir()
        (root / "whisper" / "ggml-large-v3-turbo-q5_0.bin").touch()
        server = root / "whisper-server"
        server.write_text("#!" + sys.executable + "\n" + r"""
import http.server, sys
class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200); self.end_headers()
    def do_POST(self):
        body = self.rfile.read(int(self.headers["Content-Length"]))
        assert self.path == "/inference" and b"RIFF" in body
        self.send_response(200); self.end_headers()
        if b"reject" in body: self.wfile.write(b'{"error":"bad input"}')
        elif b"filtered" in body: self.wfile.write(b'{"text":"noise","segments":[{"text":"noise","no_speech_prob":0.9}]}')
        else: self.wfile.write(b'{"text":"clear sky"}')
http.server.HTTPServer(("127.0.0.1", int(sys.argv[sys.argv.index("--port")+1])), Handler).serve_forever()
""")
        server.chmod(0o700)
        code = engine().replace("return (fixed + path)", f'return ["{root}"]')
        run_swift(self, code + """
let w = Whisper.shared, sem = DispatchSemaphore(value: 0)
Task.detached {
    w.warm()
    let old = w.startup!
    w.restart()
    let current = w.startup!
    w.stop(ifCurrent: old)
    precondition(w.startup == current && !current.isCancelled)
    let audio = [Float](repeating: 0.1, count: 16000)
    do {
        _ = try await w.transcribe(audio, prompt: "reject")
        fatalError("server error counted as success")
    } catch is Whisper.Failed {} catch { fatalError("unexpected transport failure") }
    let blank = try! await w.transcribe(audio, prompt: "filtered")
    precondition(blank.isEmpty && Whisper.finalText(blank, live: "go left", prompt: "filtered", earlier: false, pcm: audio) == "go left")
    let text = try! await w.transcribe(audio, prompt: "")
    precondition(text == "clear sky")
    w.stop()
    sem.signal()
}
sem.wait()
""", timeout=30)

    def test_status_and_sha(self):
        root = self.scratch()
        (root / "whisper").mkdir()
        (root / "whisper" / "ggml-large-v3-q5_0.bin").write_bytes(b"x")
        blob = root / "blob"; blob.write_bytes(os.urandom(5_000_000))
        out = run_swift(self, engine() + f"""
precondition(Whisper.sha256("{blob}") == "{hashlib.sha256(blob.read_bytes()).hexdigest()}")
precondition(Whisper.sha256("/nonexistent") == nil)
precondition(!Whisper.shared.ready)   // turbo (the default) is missing
Prefs.set("whisperModel", "large")
precondition(Whisper.shared.ready == (Whisper.serverPath() != nil))
let s = Whisper.shared.status()
precondition(JSONSerialization.isValidJSONObject(s))
print(String(decoding: try! JSONSerialization.data(withJSONObject: s, options: .sortedKeys), as: UTF8.self))
""")
        import json
        s = json.loads(out)
        self.assertEqual(set(s), {"server", "installing", "model", "running", "error", "models"})
        self.assertFalse(s["installing"])
        self.assertEqual((s["model"], s["running"], s["error"]), ("large", False, None))
        self.assertEqual(s["server"], shutil.which("whisper-server") is not None or os.path.exists("/opt/homebrew/bin/whisper-server"))
        self.assertEqual([(m["id"], m["have"], m["progress"]) for m in s["models"]], [("turbo", False, None), ("large", True, None), ("small", False, None)])
        self.assertEqual(s["models"][0]["size"], "574 MB")
        self.assertEqual(s["models"][1]["name"], "Large v3")

    def test_download_verifies_sha_and_never_leaves_a_bad_file(self):
        root = self.scratch()
        site = root / "site"; site.mkdir()
        data = os.urandom(3_000_000); (site / "good.bin").write_bytes(data); (site / "bad.bin").write_bytes(data)
        class Quiet(http.server.SimpleHTTPRequestHandler):
            def log_message(self, *a): pass
        handler = functools.partial(Quiet, directory=str(site))
        httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
        threading.Thread(target=httpd.serve_forever, daemon=True).start(); self.addCleanup(httpd.shutdown)
        sha = hashlib.sha256(data).hexdigest()
        run_swift(self, engine() + f"""
Whisper.base = "http://127.0.0.1:{httpd.server_address[1]}/"
Whisper.models = [Whisper.Model(id: "good", name: "Good", file: "good.bin", sha256: "{sha}", bytes: {len(data)}),
                  Whisper.Model(id: "bad", name: "Bad", file: "bad.bin", sha256: "{'0' * 64}", bytes: {len(data)}),
                  Whisper.Model(id: "gone", name: "Gone", file: "missing.bin", sha256: "{sha}", bytes: 1)]
let w = Whisper.shared, sem = DispatchSemaphore(value: 0)
func fetch(_ id: String) -> [String: Any] {{
    w.download(id) {{ sem.signal() }}
    w.download(id) {{ preconditionFailure("second download of one id") }}
    var model: [String: Any] = [:]
    for _ in 0..<200 {{
        _ = sem.wait(timeout: .now() + 0.1)
        model = (w.status()["models"] as! [[String: Any]]).first {{ $0["id"] as? String == id }}!
        if model["progress"] is NSNull {{ return model }}
    }}
    preconditionFailure("download of \\(id) never finished")
}}
let fm = FileManager.default
precondition(fetch("good")["have"] as? Bool == true && w.status()["error"] is NSNull)
precondition(fm.contents(atPath: Whisper.dir + "/good.bin")?.count == {len(data)} && !fm.fileExists(atPath: Whisper.dir + "/good.bin.part"))
precondition(fetch("bad")["have"] as? Bool == false && w.status()["error"] as? String == "The download didn’t match. Try again.")
precondition(!fm.fileExists(atPath: Whisper.dir + "/bad.bin") && !fm.fileExists(atPath: Whisper.dir + "/bad.bin.part"))
precondition(fetch("gone")["have"] as? Bool == false && w.status()["error"] as? String == Whisper.offline)
w.delete("good"); w.delete("nope")
precondition(!fm.fileExists(atPath: Whisper.dir + "/good.bin") && w.status()["error"] is NSNull)
w.download("good") {{}}; w.cancel("good")
precondition(((w.status()["models"] as! [[String: Any]])[0]["progress"]) is NSNull)
print("ok")
""", timeout=60)

    def test_meeting_passes_screen_with_vad_and_survive_no_speech(self):
        # whisper-server 1.9.5 dies on VAD + no speech + language probabilities; meeting passes never ask for probabilities.
        vad = Path(os.environ.get("ATTICUS_WHISPER_VAD", "~/.config/atticus/whisper/ggml-silero-v6.2.0.bin")).expanduser()
        if not TURBO.exists() or not vad.exists() or not shutil.which("afconvert") or not shutil.which("whisper-server") and not os.path.exists("/opt/homebrew/bin/whisper-server"):
            self.skipTest("needs whisper-server, afconvert, the turbo model and the Silero VAD model")
        if "vi_VN" not in subprocess.run(["say", "-v", "?"], capture_output=True, text=True).stdout:
            self.skipTest("needs the Vietnamese system voice")
        root = self.scratch()
        (root / "whisper").mkdir(); (root / "whisper" / TURBO.name).symlink_to(TURBO)
        site = root / "site"; site.mkdir(); shutil.copy(vad, site / "ggml-silero-v6.2.0.bin")
        class Quiet(http.server.SimpleHTTPRequestHandler):
            def log_message(self, *a): pass
        httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Quiet, directory=str(site)))
        threading.Thread(target=httpd.serve_forever, daemon=True).start(); self.addCleanup(httpd.shutdown)
        aiff, caf = root / "a.aiff", root / "a.caf"
        subprocess.run(["say", "-v", "Linh", "-o", str(aiff), "Hôm nay chúng ta sẽ bàn về kế hoạch phát hành phiên bản mới vào thứ sáu."], check=True)
        subprocess.run(["afconvert", "-f", "caff", "-d", "LEF32@16000", "-c", "1", str(aiff), str(caf)], check=True)
        data = caf.read_bytes(); (root / "v.f32").write_bytes(data[data.index(b"data") + 16:])
        out = run_swift(self, engine() + f"""
import Foundation
Whisper.vadBase = "http://127.0.0.1:{httpd.server_address[1]}/"
let voice = try! Data(contentsOf: URL(fileURLWithPath: "{root}/v.f32")).withUnsafeBytes {{ Array($0.bindMemory(to: Float.self)) }}
var y: Float = 0
let hum: [Float] = (0..<16000 * 3).map {{ _ in y = 0.92 * y + 0.08 * Float.random(in: -1...1); return y * 0.3 }}
let hiss: [Float] = (0..<16000 * 3).map {{ _ in Float.random(in: -0.02...0.02) }}
let sem = DispatchSemaphore(value: 0)
Task {{
    Whisper.shared.warm()
    precondition(!Whisper.shared.screening)                                       // no VAD model yet: this server can't screen
    let fm = FileManager.default, vad = Whisper.path(Whisper.vad)
    for _ in 0..<100 where !fm.fileExists(atPath: vad) {{ try await Task.sleep(nanoseconds: 100_000_000) }}
    precondition(Whisper.sha256(vad) == Whisper.vad.sha256 && !fm.fileExists(atPath: vad + ".part"))
    _ = try await Whisper.shared.transcribed(hiss, prompt: "", meeting: true)      // nothing in flight: moves to a server that screens
    precondition(Whisper.shared.screening, "not screening after the VAD model arrived")
    for _ in 0..<3 {{                                                              // the crash path, three times over
        let h = try await Whisper.shared.transcribed(hiss, prompt: "", language: "auto", meeting: true)
        precondition(h.text.isEmpty && h.language == nil, "hiss: \\(h)")
    }}
    let n = try await Whisper.shared.transcribed(hum, prompt: "", language: "auto", meeting: true, careful: true)
    print("hum:", n.text)
    let v = try await Whisper.shared.transcribed(voice, prompt: "", language: "auto", meeting: true, careful: true)
    print("voice:", v.text); print("lang:", v.language ?? "nil")
    precondition(Whisper.shared.status()["running"] as? Bool == true)
    Whisper.shared.stop(); sem.signal()
}}
sem.wait()
""", timeout=120)
        self.assertIn("hum: \n", out + "\n")                                   # VAD: noise reaches no decoder
        self.assertIn("phát hành", out)
        self.assertIn("lang: vietnamese", out)

    def test_live_transcription(self):
        if not TURBO.exists() or not shutil.which("afconvert") or not os.path.exists("/opt/homebrew/bin/whisper-server") and not shutil.which("whisper-server"):
            self.skipTest("needs whisper-server, afconvert and the turbo model")
        root = self.scratch()
        (root / "whisper").mkdir(); (root / "whisper" / TURBO.name).symlink_to(TURBO)
        aiff, wav = root / "a.aiff", root / "a.wav"
        subprocess.run(["say", "-o", str(aiff), "The quick brown fox jumps over the lazy dog."], check=True)
        subprocess.run(["afconvert", "-f", "WAVE", "-d", "LEF32@16000", "-c", "1", str(aiff), str(wav)], check=True)
        out = run_swift(self, engine() + f"""
let file = try! AVAudioFile(forReading: URL(fileURLWithPath: "{wav}"))
let buf = AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: AVAudioFrameCount(file.length))!
try! file.read(into: buf)
precondition(file.processingFormat.sampleRate == 16000)
let audio = WhisperAudio(); audio.append(buf)
precondition(Whisper.shared.ready)
let sem = DispatchSemaphore(value: 0)
Task {{
    Whisper.shared.warm()
    print(try await Whisper.shared.transcribe(audio.take(), prompt: ""))
    precondition(Whisper.shared.status()["running"] as? Bool == true)
    Whisper.shared.stop(); sem.signal()
}}
sem.wait()
""", timeout=90)
        self.assertIn("fox", out.lower())

    def test_meeting_text_drops_invented_and_repeated_sentences(self):
        # Every example is a junk line from a real Vietnamese meeting transcript.
        self.scratch()
        run_swift(self, engine() + """
let m = MeetingWhisper(heard: { _, _ in }, failed: { _ in })
func eq(_ a: String, _ b: String) { if a != b { print("got:", a, "want:", b); exit(1) } }
let t = Date()
eq(m.clean("Mình sẽ pick up những cái đó. Cảm ơn các bạn đã theo dõi và hẹn gặp lại.", at: t), "Mình sẽ pick up những cái đó.")
eq(m.clean("That's it for this video. Thank you for watching.", at: t), "")
eq(m.clean("If you enjoyed this video, please subscribe to my channel.", at: t), "")
eq(m.clean("Undertekster av Ai-Media", at: t), "")
eq(m.clean("Rồi với lại có cái nữa là bên test có against cái gì không. Rồi với lại có cái nữa là bên test có against cái gì không.", at: t), "Rồi với lại có cái nữa là bên test có against cái gì không.")
eq(m.clean("Rồi với lại có cái nữa là bên test có against cái gì không.", at: t.addingTimeInterval(10)), "")
eq(m.clean("share cho em xài 1 file này luôn rồi share cho em xài 1 file này luôn", at: t), "share cho em xài 1 file này luôn")
eq(m.clean("Mấy cái slide ở dưới sẽ dùng luôn.", at: t), "Mấy cái slide ở dưới sẽ dùng luôn.")
eq(m.clean("share cho em xài 1 file này luôn", at: t.addingTimeInterval(11)), "")
// real speech stays: short replies repeat, and a sentence said again a while later is new
// a sign-off stuck to real speech with no full stop between: only the sign-off goes
eq(m.clean("chị sẽ pin cái information đó thì mình sẽ pick up những Cảm ơn các bạn đã theo dõi và hẹn gặp lại.", at: t), "chị sẽ pin cái information đó thì mình sẽ pick up những")
eq(m.clean("mấy cái component này cũng cần thiết thôi Hẹn gặp lại các bạn trong những video tiếp theo.", at: t), "mấy cái component này cũng cần thiết thôi")
eq(m.clean("Please subscribe to my channel.", at: t), "")
eq(m.clean("Hãy subscribe cho kênh Ghiền Mì Gõ Để không bỏ lỡ những video hấp dẫn", at: t), "")
// 13 Nov 2026: the final in place of an answer, and a mic line's live words
eq(m.clean("Các bạn hãy đăng kí cho kênh lalaschool bề mồ bồ.", at: t), "")
eq(m.clean("Mọi người hãy đăng ký kênh để ủng hộ kênh của mình nhé.", at: t), "")
eq(m.clean("Để tập trung vào các phần tiếp theo, hãy nhấn vào phần bình luận để nhận thêm nhiều video mới nhé.", at: t), "Để tập trung vào các phần tiếp theo")
// 17 Nov 2026 interview: the sign-off's lead-in left behind, a show's welcome, and noise in inverted marks
eq(m.clean("Hãy đăng ký kênh để không bỏ lỡ.", at: t), "")
eq(m.clean("Nếu bạn muốn tham gia thêm thông tin về các loại hình ảnh của mình, hãy", at: t), "")
eq(m.clean("Chào mừng các bạn đã đến với chương trình của chúng tôi.", at: t), "")
eq(m.clean("Ok, ¡¡¡¡¡¡¡¡¡¡¡¡¡¡¡!!", at: t), "Ok,")
eq(m.clean("¡¡¡!!", at: t), "")
eq(m.clean("Hãy nghĩ thêm về cái regression plan nhé.", at: t), "Hãy nghĩ thêm về cái regression plan nhé.")
eq(m.clean("Chào mừng các bạn đến với buổi review sprint hôm nay.", at: t), "Chào mừng các bạn đến với buổi review sprint hôm nay.")
eq(m.clean("Dạ. Dạ.", at: t), "Dạ. Dạ.")
eq(m.clean("Bản 1.5 có sửa file config.json rồi nhé.", at: t), "Bản 1.5 có sửa file config.json rồi nhé.")
eq(m.clean("Thank you mọi người.", at: t), "Thank you mọi người.")
let n = MeetingWhisper(heard: { _, _ in }, failed: { _ in })
eq(n.clean("Anh kiểm tra lại giúp em nhé.", at: t), "Anh kiểm tra lại giúp em nhé.")
eq(n.clean("Anh kiểm tra lại giúp em nhé.", at: t.addingTimeInterval(120)), "Anh kiểm tra lại giúp em nhé.")
// live words are cleaned but not remembered, or the final line would be dropped as a repeat of them
eq(n.clean("Bên test review qua cái file này. Thank you for watching.", at: t, remember: false), "Bên test review qua cái file này.")
eq(n.clean("Bên test review qua cái file này.", at: t), "Bên test review qua cái file này.")
print("ok")
""", timeout=30)

    def test_meeting_language_locks_when_two_long_lines_agree(self):
        self.scratch()
        run_swift(self, engine() + """
let l = MeetingLanguage()
l.note("english", seconds: 1); l.note("english", seconds: 1)
precondition(l.pinned == nil)                                   // short lines don't count: "you" is not a language
l.note("vietnamese", seconds: 5); precondition(l.pinned == nil)
l.note("spanish", seconds: 5); l.note("vietnamese", seconds: 5); precondition(l.pinned == nil)
l.note("vietnamese", seconds: 4); precondition(l.pinned == "vietnamese")
l.note("russian", seconds: 9); l.note("russian", seconds: 9); precondition(l.pinned == "vietnamese")   // locked for the meeting
Prefs.set("whisperLanguage", "auto"); precondition(l.request == "vietnamese")
Prefs.set("whisperLanguage", "de"); precondition(l.request == nil)   // a language picked in Settings always wins
print("ok")
""", timeout=30)

    def test_meeting_prompt_names_the_terms_and_drops_read_backs(self):
        self.scratch()
        run_swift(self, engine() + """
func eq(_ a: String, _ b: String) { if a != b { print("got:", a, "want:", b); exit(1) } }
let w = MeetingWords(title: "QA sync.", names: ["Son", "Linh", "", "Son"], words: ["Playwright", "pull request", "linh", "Jira"])
eq(w.prompt, "QA sync. With Son and Linh. We talk about Playwright, pull request and Jira.")
eq(MeetingWords().prompt, "")
eq(MeetingWords(words: ["API"]).prompt, "We talk about API.")
let many = MeetingWords(title: String(repeating: "t", count: 140), names: (1...12).map { "Person\\($0)" }, words: (1...90).map { "term\\($0)" })
precondition(many.prompt.count <= 500 && many.prompt.contains("term1,") && !many.prompt.contains("Person"))   // the terms go last
let p = w.prompt
precondition(Whisper.promptEcho("We talk about Playwright, pull request and Jira.", p))   // read back whole
precondition(Whisper.promptEcho("We talk about Playwr", p))                              // cut off mid-word
precondition(Whisper.promptEcho("Playwright, pull request", p))
precondition(!Whisper.promptEcho("Playwright", p) && !Whisper.promptEcho("pull request", p))   // a term on its own can be said for real
precondition(!Whisper.promptEcho("Mình chạy Playwright trên pull request này nhé", p))
precondition(!Whisper.promptEcho("Linh ơi, Jira ticket đâu rồi?", p))
precondition(!Whisper.promptEcho("anything", ""))
print("ok")
""", timeout=30)

    def test_echo_gate_drops_the_call_heard_on_the_mic_and_nothing_of_yours(self):
        self.scratch()
        run_swift(self, engine() + """
let t0 = Date()
func at(_ a: Double, _ b: Double) -> EchoGate.Span { EchoGate.Span(start: t0.addingTimeInterval(a), end: t0.addingTimeInterval(b)) }
let theirs = [(text: "Chúng ta cần deploy bản hotfix lên production trước thứ sáu.", span: at(10, 14)),
              (text: "Anh kiểm tra lại API gateway giúp em nhé.", span: at(16, 18))]
precondition(EchoGate.echo("chúng ta cần deploy bản hotfix lên production trước thứ sáu", at(10.2, 14.3), of: theirs))      // their words off the speakers
precondition(EchoGate.echo("Chúng ta cần deploy bản hotfix lên production trước", at(10.2, 13.8), of: theirs))              // a clipped copy
precondition(!EchoGate.echo("Chúng ta cần deploy bản hotfix lên production trước thứ sáu.", at(40, 44), of: theirs))       // said again later: yours
precondition(!EchoGate.echo("Dạ vâng ạ", at(14, 15), of: theirs))                                                         // a reply always stays
precondition(!EchoGate.echo("ok", at(16, 17), of: theirs))
precondition(!EchoGate.echo("Em nghĩ mình nên deploy sau khi test xong thôi.", at(12, 15), of: theirs))                    // yours, over them
precondition(!EchoGate.echo("kiểm tra lại API gateway", at(16, 18), of: theirs))                                           // under 6 words: always yours
precondition(!EchoGate.echo("production trước thứ sáu thì chúng ta cần deploy", at(11, 14), of: theirs))                  // their words, not in their order
precondition(!EchoGate.echo("em deploy bản hotfix lên rồi anh ơi", at(11, 14), of: theirs))                                // 4 in a row of 8: yours
precondition(EchoGate.echo("Anh kiểm tra lại API gateway giúp em", at(16, 18), of: theirs))
// waits for the call, keeps order, and gives up after 6 s
let g = EchoGate(); var out: [String] = []
for l in theirs { g.heardCall(l.text, l.span) }
g.mic("Em nghĩ mình nên deploy sau khi test xong thôi.", at(12, 15), now: t0.addingTimeInterval(15)) { out.append($0) }
g.mic("Anh kiểm tra lại API gateway giúp em nhé.", at(16, 18), now: t0.addingTimeInterval(18)) { out.append($0) }
g.release(callThrough: t0.addingTimeInterval(14), now: t0.addingTimeInterval(18)); precondition(out.isEmpty)   // the call hasn't read 14-15 yet
g.release(callThrough: t0.addingTimeInterval(15), now: t0.addingTimeInterval(19)); precondition(out == ["Em nghĩ mình nên deploy sau khi test xong thôi."])
g.release(callThrough: t0.addingTimeInterval(15), now: t0.addingTimeInterval(24.5)); precondition(out.count == 2 && out[1] == "" && g.dropped == 1)   // 6 s: decided anyway
let fresh = EchoGate(); var late: [String] = []
fresh.mic("Mình sẽ review pull request này chiều nay nhé.", at(1, 4), now: t0) { late.append($0) }
fresh.mic("", at(5, 6), now: t0) { late.append($0) }
fresh.release(callThrough: .distantFuture, now: t0); precondition(late == ["Mình sẽ review pull request này chiều nay nhé.", ""])   // meeting end: all out
print("ok")
""", timeout=30)

    def test_a_line_written_in_vietnamese_moves_a_lock_on_another_language(self):
        self.scratch()
        run_swift(self, engine() + """
// 17 Nov 2026 interview: the mic locked to English translated Vietnamese, but wrote these out as said
precondition(Whisper.vietnamese("bây giờ là em là người owner của cái framework của cái automation đó"))
precondition(Whisper.vietnamese("Tất là em đã thử rồi hả?") && Whisper.vietnamese("bộ test case của em đang nhận tên là có bao nhiêu test"))
precondition(!Whisper.vietnamese("I think I know how to automate the automation part."))
precondition(!Whisper.vietnamese("Ask Nguyễn Văn Sơn to review the pull request for the checkout flow before Friday."))   // a name is not a language
precondition(!Whisper.vietnamese("Dạ"))
print("ok")
""", timeout=30)
        out = self.recheck_run(screened=False, open_text="", locked="english", locked_text="bây giờ là em là người owner của cái framework của cái automation đó")
        self.assertIn("pinned: vietnamese", out)                            # one written line is proof: no second line needed
        self.assertIn("finals: bây giờ là em là người owner", out)
        out = self.recheck_run(screened=False, open_text="", locked="english", locked_text="I want to test with the new iPhone size, which I can set in the config.")
        self.assertIn("pinned: english", out)                               # a translation looks like English: nothing to go on

    def test_garbled_answers_and_releasing_the_lock(self):
        self.scratch()
        run_swift(self, engine() + """
precondition(Whisper.garbled("") && Whisper.garbled("  . , "))
precondition(Whisper.garbled("ok ok ok ok ok ok ok ok ok"))                       // a loop: whisper lost its way
precondition(!Whisper.garbled("Dạ") && !Whisper.garbled("Dạ. Dạ. Dạ."))          // short replies are not loops
precondition(!Whisper.garbled("Chúng ta cần deploy bản hotfix lên production trước thứ sáu."))
let l = MeetingLanguage()
l.note("vietnamese", seconds: 5); l.note("vietnamese", seconds: 5); precondition(l.pinned == "vietnamese")
l.release(); precondition(l.pinned == nil)
l.note("english", seconds: 5); precondition(l.pinned == nil)                    // one clip after a release never locks
l.note("english", seconds: 5); precondition(l.pinned == "english")
print("ok")
""", timeout=30)

    def recheck_run(self, *, screened, open_text, seconds=4.0, locked="vietnamese", locked_text=""):
        """One line through MeetingWhisper with a fake pass: the locked pass hears nothing, the open one hears open_text."""
        root = self.scratch()
        aiff, caf = root / "a.aiff", root / "a.caf"
        subprocess.run(["say", "-o", str(aiff), "We need to ship the hotfix to production before Friday, then review the pull request."], check=True)
        subprocess.run(["afconvert", "-f", "caff", "-d", "LEF32@16000", "-c", "1", str(aiff), str(caf)], check=True)
        data = caf.read_bytes(); (root / "v.f32").write_bytes(data[data.index(b"data") + 16:])
        return run_swift(self, engine() + f"""
import Foundation
let voice = try! Data(contentsOf: URL(fileURLWithPath: "{root}/v.f32")).withUnsafeBytes {{ Array($0.bindMemory(to: Float.self)) }}
let clip = Array(voice.prefix(Int({seconds} * 16000))) + [Float](repeating: 0, count: 16000)
final class Calls: @unchecked Sendable {{ let lock = NSLock(); var all: [String] = [] }}
let calls = Calls(), lang = MeetingLanguage()
lang.note("{locked}", seconds: 5); lang.note("{locked}", seconds: 5)
Prefs.set("whisperLanguage", "auto")
var finals: [String] = []
let m = MeetingWhisper(language: lang, heard: {{ t, final in if final {{ finals.append(t) }} }}, failed: {{ print("failed", $0); exit(1) }},
    pass: {{ _, _, language, careful in
        calls.lock.withLock {{ calls.all.append("\\(language ?? "nil")/\\(careful ? "beam" : "greedy")") }}
        return language == "auto" ? ({json.dumps(open_text, ensure_ascii=False)}, "english") : ({json.dumps(locked_text, ensure_ascii=False)}, language)
    }}, screened: {{ {"true" if screened else "false"} }})
let b = AVAudioPCMBuffer(pcmFormat: AVAudioFormat(standardFormatWithSampleRate: 16000, channels: 1)!, frameCapacity: AVAudioFrameCount(clip.count))!
b.frameLength = AVAudioFrameCount(clip.count); clip.withUnsafeBufferPointer {{ b.floatChannelData![0].update(from: $0.baseAddress!, count: clip.count) }}
m.audio.append(b)
Timer.scheduledTimer(withTimeInterval: 0.25, repeats: true) {{ _ in m.tick() }}
DispatchQueue.main.asyncAfter(deadline: .now() + 4) {{
    print("calls:", calls.lock.withLock {{ calls.all }}.filter {{ $0.hasSuffix("beam") }}.joined(separator: " "))
    print("finals:", finals.joined(separator: " | ")); print("pinned:", lang.pinned ?? "nil"); exit(0)
}}
RunLoop.main.run()
""", timeout=60)

    def test_locked_stream_asks_again_open_and_releases_on_a_clear_answer(self):
        out = self.recheck_run(screened=True, open_text="We need to ship the hotfix to production before Friday.")
        self.assertIn("calls: vietnamese/beam auto/beam", out)               # finals are careful; the open pass came second
        self.assertIn("finals: We need to ship the hotfix to production before Friday.", out)
        self.assertIn("pinned: nil", out)                                   # released; one line never locks again

    def test_lock_stays_without_vad_or_on_a_weak_open_answer(self):
        out = self.recheck_run(screened=False, open_text="We need to ship the hotfix to production before Friday.")
        self.assertIn("calls: vietnamese/beam\n", out)                       # no VAD: an open pass over noise is how junk came back
        self.assertIn("pinned: vietnamese", out)
        out = self.recheck_run(screened=True, open_text="Угу угу")
        self.assertIn("calls: vietnamese/beam auto/beam", out)
        self.assertIn("pinned: vietnamese", out)                            # a short open answer never takes over
        self.assertNotIn("Угу", out.split("finals:")[1].split("\n")[0])
        out = self.recheck_run(screened=True, open_text="We need to ship the hotfix to production.", seconds=1.5)
        self.assertIn("pinned: vietnamese", out)                            # under 2 s of voice: too little to judge the lock

    def quiet_stream_run(self, *, lead, peak, live="", final="heard it"):
        """A stream: `lead` seconds of background ("hush" or "hiss"), then the `say` voice scaled to `peak`, then a pause."""
        root = self.scratch()
        aiff, caf = root / "a.aiff", root / "a.caf"
        subprocess.run(["say", "-o", str(aiff), "We need to ship the hotfix to production before Friday."], check=True)
        subprocess.run(["afconvert", "-f", "caff", "-d", "LEF32@16000", "-c", "1", str(aiff), str(caf)], check=True)
        data = caf.read_bytes(); (root / "v.f32").write_bytes(data[data.index(b"data") + 16:])
        return run_swift(self, engine() + f"""
import Foundation
let raw = try! Data(contentsOf: URL(fileURLWithPath: "{root}/v.f32")).withUnsafeBytes {{ Array($0.bindMemory(to: Float.self)) }}
let top = raw.map {{ abs($0) }}.max()!, voice = raw.map {{ $0 / top * {peak} }}
func bed(_ s: Double) -> [Float] {{ (0..<Int(s * 16000)).map {{ _ in Float.random(in: {"-0.0005...0.0005" if lead == "hush" else "-0.015...0.015"}) }} }}
let all = bed(3) + ({"voice + bed(1.5)" if lead == "hush" else "bed(3)"})
final class Calls: @unchecked Sendable {{ let lock = NSLock(); var n = 0 }}
let calls = Calls()
var finals: [String] = []
let m = MeetingWhisper(heard: {{ t, final in if final && !t.isEmpty {{ finals.append(t) }} }}, failed: {{ print("failed", $0); exit(1) }},
    pass: {{ _, _, _, careful in calls.lock.withLock {{ calls.n += 1 }}; return (careful ? {json.dumps(final, ensure_ascii=False)} : {json.dumps(live, ensure_ascii=False)}, nil) }}, screened: {{ false }})
var at = 0
Timer.scheduledTimer(withTimeInterval: 0.1, repeats: true) {{ t in
    guard at < all.count else {{ t.invalidate(); return }}
    let piece = Array(all[at..<min(all.count, at + 1600)]); at += piece.count
    let b = AVAudioPCMBuffer(pcmFormat: AVAudioFormat(standardFormatWithSampleRate: 16000, channels: 1)!, frameCapacity: AVAudioFrameCount(piece.count))!
    b.frameLength = AVAudioFrameCount(piece.count); piece.withUnsafeBufferPointer {{ b.floatChannelData![0].update(from: $0.baseAddress!, count: piece.count) }}
    m.audio.append(b)
}}
Timer.scheduledTimer(withTimeInterval: 0.25, repeats: true) {{ _ in m.tick() }}
DispatchQueue.main.asyncAfter(deadline: .now() + Double(all.count) / 16000 + 2) {{
    print("finals:", finals.joined(separator: " | ")); print("passes:", calls.lock.withLock {{ calls.n }})
    print(String(format: "level: %.4f", m.level)); print("summary:", m.summary); exit(0)
}}
RunLoop.main.run()
""", timeout=60)

    def test_quiet_mic_is_heard_against_its_own_noise_floor(self):
        self.scratch()
        run_swift(self, engine() + """
precondition(MeetingWhisper.level(floor: 0) == 0.005 && MeetingWhisper.level(floor: 0.003) == 0.009 && MeetingWhisper.level(floor: 0.05) == 0.02)
let quiet = [Float](repeating: 0.012, count: 8000)
precondition(!MeetingWhisper.hasSpeech(quiet) && MeetingWhisper.hasSpeech(quiet, level: 0.005))   // the old fixed 0.02 never heard it
print("ok")
""", timeout=30)
        out = self.quiet_stream_run(lead="hush", peak=0.012)   # a quiet headset in a quiet room
        self.assertIn("finals: heard it", out)
        self.assertIn("level: 0.0050", out)
        self.assertRegex(out, r"1 sent, 1 with words")

    def test_final_that_drops_most_of_the_live_words_keeps_the_live_words(self):
        # 13 Nov 2026: 79 live words of an answer came back from the final pass as "Các bạn hãy đăng kí cho kênh lalaschool"
        said = "Về hai cái Scrum team này thì cái team mà em được assign chính vẫn là cái team làm về core của frontend."
        out = self.quiet_stream_run(lead="hush", peak=0.3, live=said, final="Tạm biệt.")
        self.assertIn("finals: " + said + "\n", out)
        self.assertIn("1 kept live words", out)
        out = self.quiet_stream_run(lead="hush", peak=0.3, live=said, final="Về hai cái Scrum team này thì cái team em được assign chính là team core frontend.")
        self.assertIn("finals: Về hai cái Scrum team này thì cái team em được assign chính là team core frontend.\n", out)   # a fair final wins
        self.assertIn("0 kept live words", out)
        self.scratch()
        run_swift(self, engine() + """
precondition(!MeetingWhisper.keepsDraft(final: "", draft: "dạ đúng rồi anh"))                   // too few live words to trust
precondition(!MeetingWhisper.keepsDraft(final: "", draft: "ok ok ok ok ok ok ok ok ok ok"))     // live words looping
precondition(!MeetingWhisper.keepsDraft(final: "", draft: "Để tập trung vào các phần tiếp theo, hãy nhấn vào phần bình luận để nhận thêm nhiều video mới nhé."))   // a sign-off live
precondition(MeetingWhisper.keepsDraft(final: "sẽ muốn deliver", draft: "có một cái buổi catch up để mà follow vào những cái tiến độ mà Dev họ đã làm"))
print("ok")
""", timeout=30)

    def test_server_keeps_timestamps_so_long_clips_are_read_to_the_end(self):
        # -nt made whisper.cpp skip what the decoder hadn't reached in each 30 s window: a sentence of a 38 s clip, with beam 5
        source = (ROOT / "Atticus.swift").read_text()
        launch = source[source.index('"$0" -m "$1"'):].split("\n")[0]
        self.assertNotIn(" -nt ", launch)

    def test_hiss_in_a_noisy_room_still_never_reaches_whisper(self):
        out = self.quiet_stream_run(lead="hiss", peak=0)
        self.assertIn("passes: 0", out)
        self.assertIn("level: 0.0200", out)                                   # the cap: never stricter or looser than before for noise

    def test_meeting_speech_check_hears_voices_not_noise(self):
        if not shutil.which("afconvert"):
            self.skipTest("needs afconvert")
        if "vi_VN" not in subprocess.run(["say", "-v", "?"], capture_output=True, text=True).stdout:
            self.skipTest("needs the Vietnamese system voice")
        root = self.scratch()
        aiff, caf = root / "a.aiff", root / "a.caf"
        subprocess.run(["say", "-v", "Linh", "-o", str(aiff), "Xin chào mọi người, hôm nay chúng ta bàn về kế hoạch phát hành."], check=True)
        subprocess.run(["afconvert", "-f", "caff", "-d", "LEF32@16000", "-c", "1", str(aiff), str(caf)], check=True)
        data = caf.read_bytes(); (root / "v.f32").write_bytes(data[data.index(b"data") + 16:])
        run_swift(self, engine() + f"""
let voice = try! Data(contentsOf: URL(fileURLWithPath: "{root}/v.f32")).withUnsafeBytes {{ Array($0.bindMemory(to: Float.self)) }}
func room(_ secs: Int, _ a: Float) -> [Float] {{   // low-passed noise that swells, loud enough to pass the level gate
    var y: Float = 0
    return (0..<secs * 16000).map {{ i in y = 0.92 * y + 0.08 * Float.random(in: -1...1); return y * a * (0.5 + 0.5 * sin(Float(i) / 16000 * 2 * .pi * 0.4)) * 4 }}
}}
precondition(MeetingWhisper.isSpeech(voice), "voice")
precondition(MeetingWhisper.isSpeech(Array(voice[8000..<32000])), "1.5 s of voice")
precondition(!MeetingWhisper.isSpeech(room(5, 0.05)), "room")
precondition(!MeetingWhisper.isSpeech(room(20, 0.05)), "long room")
precondition(!MeetingWhisper.isSpeech(Array(voice[8000..<17600])), "0.6 s invents a whole sentence: too short to send")
print("ok")
""", timeout=30)

    def test_meeting_lines_close_at_the_last_pause(self):
        self.scratch()
        run_swift(self, engine() + """
func q(_ s: Double) -> [Float] { [Float](repeating: 0.001, count: Int(s * 16000)) }
func v(_ s: Double) -> [Float] { [Float](repeating: 0.2, count: Int(s * 16000)) }
precondition(MeetingWhisper.cut(v(3)) == nil)                                 // still talking
precondition(MeetingWhisper.cut(v(1) + q(0.5) + v(1)) == nil)                 // a breath is not a pause
let one = MeetingWhisper.cut(v(2) + q(0.8))!
precondition(one.speech && one.end == Int(2.8 * 16000) / 320 * 320)
let behind = MeetingWhisper.cut(v(2) + q(1) + v(2) + q(1) + v(1))!             // a slow pass missed two pauses: one pass catches up
precondition(behind.speech && behind.end == 6 * 16000)
let hush = MeetingWhisper.cut(q(2))!
precondition(!hush.speech && hush.end == 2 * 16000)
let click = MeetingWhisper.cut(q(1) + v(0.05) + q(1))!                         // a key click is not speech
precondition(!click.speech)
var noise = [Float](repeating: 0, count: 3 * 16000); for i in noise.indices { noise[i] = Float.random(in: -0.015...0.015) }
precondition(!MeetingWhisper.cut(noise)!.speech)                               // room noise never reaches Whisper
precondition(MeetingWhisper.hasSpeech(v(0.3)) && !MeetingWhisper.hasSpeech(v(0.1)) && !MeetingWhisper.hasSpeech(noise))
let a = WhisperAudio(), f = AVAudioFormat(standardFormatWithSampleRate: 16000, channels: 1)!
let b = AVAudioPCMBuffer(pcmFormat: f, frameCapacity: 1600)!; b.frameLength = 1600
a.append(b)
precondition(a.take(600).count == 600 && a.snapshot().count == 1000)
precondition(Whisper.withoutInvented("Hãy subscribe cho kênh La La School Để không bỏ lỡ những video hấp dẫn") == "" && Whisper.withoutInvented(" Hãy subscribe cho kênh Ghiền Mì Gõ") == "")
precondition(Whisper.withoutInvented("Chúng ta cần deploy bản hotfix lên production trước thứ sáu.") == "Chúng ta cần deploy bản hotfix lên production trước thứ sáu.")
precondition(Whisper.withoutInvented("Mình deploy thôi Cảm ơn các bạn đã theo dõi.") == "Mình deploy thôi")
// 17 Nov 2026: only the tail of the sign-off came back, over and over
precondition(Whisper.withoutInvented(" video hấp dẫn") == "" && Whisper.withoutInvented("những video hấp dẫn") == "")
precondition(Whisper.withoutInvented("Ơ coi tuyết rơi này nọ rồi video hấp dẫn") == "Ơ coi tuyết rơi này nọ rồi")
// segments come untrimmed: one that starts a word starts with a space, one that goes on with a word doesn't
precondition(Whisper.said([" Atlanta không có tuyết đ", "úng không?"]) == "Atlanta không có tuyết đúng không?")
precondition(Whisper.said([" họ dự báo là ti", "ết nó sẽ đổ dày á,", " thì họ rải m", "ấy cái đá."]) == "họ dự báo là tiết nó sẽ đổ dày á, thì họ rải mấy cái đá.")
precondition(Whisper.said([" Mình deploy thôi", " Cảm ơn các bạn đã theo dõi.", " Dạ."]) == "Mình deploy thôi Dạ.")
precondition(Whisper.said([" Anh S", "ơn có update gì không?"]) == "Anh Sơn có update gì không?" && Whisper.said([]) == "")
print("ok")
""", timeout=30)

    def test_voice_asks_work_in_whisper_meetings(self):
        source = (ROOT / "Atticus.swift").read_text()
        self.assertIn("guard micAnalyzer != nil || micWhisper != nil, !demo", source)   # Whisper meetings have no SpeechAnalyzer

    def test_meeting_both_streams_mixed_english_noise_and_abrupt_end(self):
        # The real shape of a call: both streams share one server, Vietnamese with English terms, room noise, and audio that just stops.
        if not TURBO.exists() or not shutil.which("afconvert") or not os.path.exists("/opt/homebrew/bin/whisper-server") and not shutil.which("whisper-server"):
            self.skipTest("needs whisper-server, afconvert and the turbo model")
        voices = subprocess.run(["say", "-v", "?"], capture_output=True, text=True).stdout
        if "vi_VN" not in voices or "Samantha" not in voices:
            self.skipTest("needs the Vietnamese and Samantha system voices")
        root = self.scratch()
        (root / "whisper").mkdir(); (root / "whisper" / TURBO.name).symlink_to(TURBO)
        def speak(name, parts):
            raw = bytearray()
            for i, (voice, text) in enumerate(parts):
                aiff, wav = root / f"{name}{i}.aiff", root / f"{name}{i}.caf"
                subprocess.run(["say", "-v", voice, "-o", str(aiff), text], check=True)
                subprocess.run(["afconvert", "-f", "caff", "-d", "LEF32@16000", "-c", "1", str(aiff), str(wav)], check=True)
                data = wav.read_bytes(); raw += data[data.index(b"data") + 16:]
            return bytes(raw)
        V, E = "Linh", "Samantha"
        quiet = lambda s: b"\0\0\0\0" * int(s * 16000)
        call = speak("c1", [(V, "Chúng ta cần"), (E, "deploy"), (V, "bản"), (E, "hotfix"), (V, "lên"), (E, "production"), (V, "trước thứ sáu.")]) + quiet(1.5) \
            + speak("c2", [(V, "Anh kiểm tra lại"), (E, "API gateway"), (V, "giúp em nhé.")])   # stops dead: no silence after
        mic = quiet(2) + speak("m1", [(V, "Nếu lỗi thì mình"), (E, "rollback"), (V, "rồi mở một"), (E, "pull request"), (V, "mới.")]) + quiet(1.5)
        (root / "call.f32").write_bytes(call); (root / "mic.f32").write_bytes(mic)
        out = run_swift(self, engine() + f"""
import Foundation
func load(_ p: String) -> [Float] {{ try! Data(contentsOf: URL(fileURLWithPath: p)).withUnsafeBytes {{ Array($0.bindMemory(to: Float.self)) }} }}
var y: Float = 0
let noise: [Float] = (0..<16000 * 10).map {{ i in y = 0.92 * y + 0.08 * Float.random(in: -1...1); return y * 0.2 * (0.5 + 0.5 * sin(Float(i) / 16000 * 2 * .pi * 0.4)) }}
let callAudio = load("{root}/call.f32"), micAudio = load("{root}/mic.f32") + noise
var callFinals: [String] = [], micFinals: [String] = []
let c = MeetingWhisper(heard: {{ t, final in if final && !t.isEmpty {{ callFinals.append(t) }} }}, failed: {{ print("failed", $0); exit(1) }})
let m = MeetingWhisper(heard: {{ t, final in if final && !t.isEmpty {{ micFinals.append(t) }} }}, failed: {{ print("failed", $0); exit(1) }})
Whisper.shared.warm()
func feed(_ w: MeetingWhisper, _ all: [Float]) {{
    var at = 0
    Timer.scheduledTimer(withTimeInterval: 0.1, repeats: true) {{ t in
        guard at < all.count else {{ t.invalidate(); return }}
        let piece = Array(all[at..<min(all.count, at + 1600)]); at += piece.count
        let b = AVAudioPCMBuffer(pcmFormat: AVAudioFormat(standardFormatWithSampleRate: 16000, channels: 1)!, frameCapacity: AVAudioFrameCount(piece.count))!
        b.frameLength = AVAudioFrameCount(piece.count); piece.withUnsafeBufferPointer {{ b.floatChannelData![0].update(from: $0.baseAddress!, count: piece.count) }}
        w.audio.append(b)
    }}
}}
feed(c, callAudio); feed(m, micAudio)
Timer.scheduledTimer(withTimeInterval: 0.25, repeats: true) {{ _ in c.tick(); m.tick() }}
DispatchQueue.main.asyncAfter(deadline: .now() + {len(mic) / 64000 + 10 + 15}) {{
    print("call:", callFinals.joined(separator: " | ")); print("mic:", micFinals.joined(separator: " | "))
    print("open:", c.audio.seconds, m.audio.seconds); Whisper.shared.stop(); exit(0)
}}
RunLoop.main.run()
""", timeout=120)
        lines = dict(line.split(":", 1) for line in out.splitlines() if ":" in line)
        self.assertEqual(lines["open"].split(), ["0.0", "0.0"], out)   # nothing stranded, even after audio stops dead
        self.assertIn("production", lines["call"].lower(), out)
        self.assertIn("api", lines["call"].lower(), out)               # the abrupt last line closed
        self.assertIn("rollback", lines["mic"].lower(), out)
        self.assertNotIn("subscribe", lines["mic"].lower(), out)       # noise invented nothing
        self.assertEqual(lines["mic"].count("|"), 0, out)              # the noise made no line of its own

    def test_meeting_stream_hears_vietnamese(self):
        # Meetings on Whisper: audio arrives in 0.1 s pieces like the capture stream; live words first, a pause closes the line.
        if not TURBO.exists() or not shutil.which("afconvert") or not os.path.exists("/opt/homebrew/bin/whisper-server") and not shutil.which("whisper-server"):
            self.skipTest("needs whisper-server, afconvert and the turbo model")
        if "vi_VN" not in subprocess.run(["say", "-v", "?"], capture_output=True, text=True).stdout:
            self.skipTest("needs the Vietnamese system voice")
        root = self.scratch()
        (root / "whisper").mkdir(); (root / "whisper" / TURBO.name).symlink_to(TURBO)
        aiff, wav = root / "a.aiff", root / "a.wav"
        subprocess.run(["say", "-v", "Linh", "-o", str(aiff), "Xin chào mọi người. Hôm nay chúng ta sẽ bàn về kế hoạch phát hành phiên bản mới vào thứ sáu."], check=True)
        subprocess.run(["afconvert", "-f", "WAVE", "-d", "LEF32@16000", "-c", "1", str(aiff), str(wav)], check=True)
        out = run_swift(self, engine() + f"""
let file = try! AVAudioFile(forReading: URL(fileURLWithPath: "{wav}"))
let buf = AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: AVAudioFrameCount(file.length))!
try! file.read(into: buf)
let all = Array(UnsafeBufferPointer(start: buf.floatChannelData![0], count: Int(buf.frameLength))) + [Float](repeating: 0, count: 24000)
var live = 0, finals: [String] = []
let m = MeetingWhisper(heard: {{ text, final in if final {{ if !text.isEmpty {{ finals.append(text) }} }} else {{ live += 1 }} }}, failed: {{ print("failed", $0); exit(1) }})
Whisper.shared.warm()
var at = 0
Timer.scheduledTimer(withTimeInterval: 0.1, repeats: true) {{ _ in   // real time, then a pause
    guard at < all.count else {{ return }}
    let piece = Array(all[at..<min(all.count, at + 1600)]); at += piece.count
    let b = AVAudioPCMBuffer(pcmFormat: AVAudioFormat(standardFormatWithSampleRate: 16000, channels: 1)!, frameCapacity: AVAudioFrameCount(piece.count))!
    b.frameLength = AVAudioFrameCount(piece.count); piece.withUnsafeBufferPointer {{ b.floatChannelData![0].update(from: $0.baseAddress!, count: piece.count) }}
    m.audio.append(b)
}}
Timer.scheduledTimer(withTimeInterval: 0.25, repeats: true) {{ _ in m.tick() }}
Timer.scheduledTimer(withTimeInterval: 1, repeats: true) {{ _ in
    guard at >= all.count, !finals.isEmpty else {{ return }}
    print("live", live); print(finals.joined(separator: " | ")); Whisper.shared.stop(); exit(0)
}}
DispatchQueue.main.asyncAfter(deadline: .now() + 60) {{ print("timed out", live, finals); exit(1) }}
RunLoop.main.run()
""", timeout=90)
        self.assertRegex(out, r"live [1-9]")
        self.assertIn("chào", out.lower())
        self.assertIn("phiên bản", out.lower())


if __name__ == "__main__":
    unittest.main()
