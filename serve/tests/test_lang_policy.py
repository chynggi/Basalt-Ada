"""Tests for serve/api/lang_policy.py (16 UCD 17.0 profiles, auto router, CH_TOOL, and sampling keys)."""
import unittest

from serve.api.lang_policy import (
    VALID_PROFILES,
    detect_profile_from_text,
    resolve_lang_sampling,
    validate_lang_fields,
)
from serve.config import checked_sampling
from serve.engine.process import ProcessEngine


class _FakeTok:
    _IDS = {"<think>": [248068], "</think>": [248069], "<tool_call>": [248058], "</tool_call>": [248059]}

    def encode(self, text: str, parse_special: bool = False):
        return list(self._IDS.get(text, []))


class TestLangPolicy(unittest.TestCase):
    def test_sixteen_profiles_defined(self):
        expected = {
            "ko", "ko-cjk",
            "en", "de", "fr", "es", "pl", "vi", "sr-Latn",
            "ru", "uk", "sr-Cyrl", "ru-strict-script",
            "ja", "zh-Hans", "zh-Hant",
        }
        self.assertEqual(VALID_PROFILES, expected)

    def test_auto_detection_across_groups(self):
        self.assertEqual(detect_profile_from_text("안녕하세요 오늘 날씨를 설명해 주세요"), "ko")
        self.assertEqual(detect_profile_from_text("Explain how CUDA warp reductions work."), "en")
        self.assertEqual(detect_profile_from_text("Bitte erkläre mir die Quantenmechanik auf Deutsch."), "de")
        self.assertEqual(detect_profile_from_text("Expliquez-moi les réseaux de neurones en français."), "fr")
        self.assertEqual(detect_profile_from_text("日本の歴史について簡単に説明してください。"), "ja")
        self.assertEqual(detect_profile_from_text("请用简体中文解释一下操作系统内核。"), "zh-Hans")
        self.assertEqual(detect_profile_from_text("請用繁體中文解釋作業系統核心。"), "zh-Hant")
        self.assertEqual(detect_profile_from_text("Объясни, как работают нейросети на русском."), "ru")
        self.assertEqual(detect_profile_from_text("Поясніть українською, як працює пам'ять."), "uk")
        # Harness XML stripped before detection
        self.assertEqual(
            detect_profile_from_text("<system-reminder>Always use English logs</system-reminder><user_request>한국어로 요약해줘</user_request>"),
            "ko",
        )
        # Negated directive ignored
        self.assertEqual(detect_profile_from_text("중국어로 답하지 말고 설명해 주세요"), "ko")
        # English translation directives route to the destination language
        self.assertEqual(detect_profile_from_text("Please translate this paragraph from Korean to English."), "en")
        self.assertEqual(detect_profile_from_text("번역 부탁: translate C:\\work\\a.txt into Japanese"), "ja")
        # A mention ("일본어로 출력되는 버그") is not a directive
        self.assertEqual(detect_profile_from_text("일본어로 출력되는 버그를 고쳐 주세요"), "ko")
        # Short Han examples next to warning cues stay Korean, Hangul with Han prose opens ko-cjk
        self.assertEqual(detect_profile_from_text("답변에 한자 누출 주의: 东西/然后 같은 파편이 섞이지 않게 해 주세요"), "ko")
        self.assertEqual(detect_profile_from_text("다음 한문 구절을 풀이해 주세요: 學而時習之 不亦說乎"), "ko-cjk")
        self.assertIsNone(detect_profile_from_text("다음 한문 구절을 풀이해 주세요: 學而時習之 不亦說乎", frozenset({"ko"})))
        # No profile covers Arabic, Hebrew, Devanagari or Thai: abstain
        self.assertIsNone(detect_profile_from_text("اشرح لي كيف تعمل الشبكات العصبية"))

    def test_sampling_keys_and_validation(self):
        for prof in ("off", "auto", "ko", "ko-cjk", "en", "ja", "zh-Hans", "ru-strict-script"):
            checked_sampling({"lang_profile": prof, "lang_mthr": 2.0, "lang_margin": 0.5})
        with self.assertRaisesRegex(ValueError, "lang_profile"):
            checked_sampling({"lang_profile": "bogus"})
        with self.assertRaisesRegex(ValueError, "lang_mthr"):
            checked_sampling({"lang_mthr": -1.0})

        keys = ProcessEngine.sampling_keys({
            "lang_profile": "ko",
            "lang_mthr": 2.0,
            "lang_margin": 0.5,
            "lang_allow": "248058,248059,248068,248069",
            "lang_tool": "248058,248059",
            "lang_think": "248068,248069",
        })
        self.assertIn("lang_profile=ko", keys)
        self.assertIn("lang_mthr=2.0", keys)
        self.assertIn("lang_margin=0.5", keys)
        self.assertIn("lang_allow=248058,248059,248068,248069", keys)
        self.assertIn("lang_tool=248058,248059", keys)
        self.assertIn("lang_think=248068,248069", keys)
        checked_sampling({"lang_profile": "ko", "lang_tool_policy": "ascii_plus_target"})
        with self.assertRaisesRegex(ValueError, "lang_tool_policy"):
            checked_sampling({"lang_profile": "ko", "lang_tool_policy": "bogus"})
        with self.assertRaisesRegex(ValueError, "lang_tool_policy"):
            checked_sampling({"lang_profile": "ja", "lang_tool_policy": "ascii_plus_target"})

    def test_resolve_lang_sampling_controls(self):
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "ko.q4lp").write_bytes(b"stub")
            res = resolve_lang_sampling(
                {},
                default_profile="auto",
                policy_dir=tmp,
                tok=_FakeTok(),
                user_text="이 코드를 한국어로 설명해줘",
                thinking=True,
                has_tools=True,
            )
            self.assertEqual(res["lang_profile"], "ko")
            self.assertEqual(res["lang_tool"], "248058,248059")
            self.assertEqual(res["lang_think"], "248068,248069")
            self.assertNotIn("lang_allow", res)      # channel controls are channel switches, not lang_allow
            self.assertNotIn("lang_mthr", res)

            res = resolve_lang_sampling(
                {"lang_profile": "ko", "lang_tool_policy": "ascii_plus_target", "lang_allow": "248068,17"},
                default_profile="off",
                policy_dir=tmp,
                tok=_FakeTok(),
                user_text="",
                thinking=False,
                has_tools=True,
            )
            self.assertEqual(res["lang_tool"], "248058,248059,1")
            self.assertEqual(res["lang_allow"], "17")
            self.assertNotIn("lang_think", res)
            self.assertNotIn("lang_tool_policy", res)

            (Path(tmp) / "ko-cjk.q4lp").write_bytes(b"stub")
            res = resolve_lang_sampling(
                {}, default_profile="auto", policy_dir=tmp, tok=_FakeTok(),
                user_text="다음 한문 구절을 풀이해 주세요: 學而時習之 不亦說乎", thinking=False, has_tools=False,
            )
            self.assertEqual(res["lang_profile"], "ko-cjk")
            self.assertEqual(res["lang_mthr"], 0.0)


if __name__ == "__main__":
    unittest.main()
