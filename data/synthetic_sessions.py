"""
Synthetic session generator for the IM-CoT Sentinel end-to-end demo.

This does NOT touch real DAIC-WOZ data. It exists to prove the wiring
of Pipelines -> SemanticBridge -> InferenceEngine -> Metrics is correct,
using hand-authored transcript segments with KNOWN, plausible ground
truth PHQ-8 labels (loosely calibrated to PHQ-8 scoring conventions,
NOT clinically validated) so the eval loop has something honest to score
against.

Six synthetic sessions: three skew "depressed-presentation" text,
three skew "non-depressed-presentation" text, replicating the ~30%
positive-class prevalence reported for real DAIC-WOZ.
"""

from typing import Dict, List


def _seg(start, end, text):
    return {"start": start, "end": end, "text": text}


# Sessions with language and pacing designed to trigger the bridge's
# depression-relevant tags (absolutist words, negative sentiment,
# minimal/slow responses, rumination markers).
DEPRESSED_SESSIONS: List[Dict] = [
    {
        "session_id": "SYN_D01",
        "phq8_score": 17,
        "phq8_binary": 1,
        "segments": [
            _seg(0.0, 6.0, "I just feel like nothing ever works out for me. It's always the same."),
            _seg(9.5, 13.0, "I don't know."),
            _seg(17.0, 24.0, "I keep thinking about it over and over. I can't stop."),
            _seg(28.0, 30.5, "Tired."),
            _seg(35.0, 42.0, "Nobody understands. I feel completely alone all the time."),
        ],
    },
    {
        "session_id": "SYN_D02",
        "phq8_score": 14,
        "phq8_binary": 1,
        "segments": [
            _seg(0.0, 5.0, "I haven't been sleeping well at all."),
            _seg(8.0, 9.2, "No."),
            _seg(13.0, 21.0, "I used to enjoy things but now nothing feels worth it. Everything is pointless."),
            _seg(25.0, 27.0, "I guess."),
            _seg(31.0, 38.0, "I feel worthless most days, like I'm a burden to everyone."),
        ],
    },
    {
        "session_id": "SYN_D03",
        "phq8_score": 20,
        "phq8_binary": 1,
        "segments": [
            _seg(0.0, 4.0, "Not good."),
            _seg(8.0, 15.0, "I always mess everything up. Every time I try, it fails completely."),
            _seg(19.0, 20.5, "I don't know."),
            _seg(25.0, 33.0, "I've been having thoughts about just not being here anymore."),
            _seg(38.0, 40.0, "Hopeless."),
        ],
    },
]

NON_DEPRESSED_SESSIONS: List[Dict] = [
    {
        "session_id": "SYN_N01",
        "phq8_score": 2,
        "phq8_binary": 0,
        "segments": [
            _seg(0.0, 4.0, "I've been doing pretty well, actually!"),
            _seg(4.5, 10.0, "Work has been busy but I enjoy it, and I've been seeing friends most weekends."),
            _seg(10.5, 16.0, "I started a new hobby recently, learning guitar, and it's been really fun."),
            _seg(16.5, 22.0, "Sleep is fine, I feel energetic most days."),
        ],
    },
    {
        "session_id": "SYN_N02",
        "phq8_score": 4,
        "phq8_binary": 0,
        "segments": [
            _seg(0.0, 5.0, "Things are good overall, some stress with exams but that's normal."),
            _seg(5.5, 12.0, "I still go out with friends and enjoy cooking on weekends."),
            _seg(12.5, 18.0, "I feel like I'm managing everything okay, nothing major bothering me."),
        ],
    },
    {
        "session_id": "SYN_N03",
        "phq8_score": 1,
        "phq8_binary": 0,
        "segments": [
            _seg(0.0, 6.0, "Honestly things have been great, I got a promotion recently and I'm excited about it."),
            _seg(6.5, 13.0, "I've been sleeping well and staying active, going for runs most mornings."),
            _seg(13.5, 19.0, "My mood has been consistently good, no real complaints."),
        ],
    },
]

ALL_SESSIONS = DEPRESSED_SESSIONS + NON_DEPRESSED_SESSIONS
