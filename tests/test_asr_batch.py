import tempfile
import unittest
from pathlib import Path
import ASR_batch

class BatchDiscoveryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        (self.root / "a.mkv").write_text("a")
        (self.root / "b.mp4").write_text("b")
        (self.root / "ignore.txt").write_text("x")
        (self.root / "sub").mkdir()
        (self.root / "sub" / "c.mkv").write_text("c")
        (self.root / "sub" / "d.wav").write_text("d")

    def tearDown(self):
        self.temp.cleanup()

    def test_folder_non_recursive(self):
        files, missing = ASR_batch.collect_media_files([str(self.root)])
        self.assertEqual([p.name for p in files], ["a.mkv", "b.mp4"])
        self.assertEqual(missing, [])

    def test_folder_recursive(self):
        files, _ = ASR_batch.collect_media_files([str(self.root)], recursive=True)
        self.assertEqual({p.name for p in files}, {"a.mkv", "b.mp4", "c.mkv", "d.wav"})

    def test_wildcard(self):
        files, _ = ASR_batch.collect_media_files([str(self.root / "a*.mkv")])
        self.assertEqual([p.name for p in files], ["a.mkv"])

    def test_recursive_wildcard(self):
        files, _ = ASR_batch.collect_media_files([str(self.root / "*.mkv")], recursive=True)
        self.assertEqual({p.name for p in files}, {"a.mkv", "c.mkv"})

    def test_deduplicate_multiple_sources(self):
        files, _ = ASR_batch.collect_media_files(
            [str(self.root), str(self.root / "a.mkv"), str(self.root / "*.mkv")], recursive=True)
        self.assertEqual(len(files), 4)

    def test_custom_extensions(self):
        files, _ = ASR_batch.collect_media_files(
            [str(self.root)], extensions=ASR_batch.parse_extensions(".wav"), recursive=True)
        self.assertEqual([p.name for p in files], ["d.wav"])

    def test_unmatched_source(self):
        files, missing = ASR_batch.collect_media_files([str(self.root / "none*.mkv")])
        self.assertEqual(files, [])
        self.assertEqual(len(missing), 1)

    def test_language_aliases(self):
        self.assertEqual(ASR_batch.language_value("ja"), "Japanese")
        self.assertEqual(ASR_batch.language_value("英语"), "English")
        self.assertEqual(ASR_batch.language_value("ko"), "Korean")

    def test_empty_extensions_rejected(self):
        with self.assertRaises(ValueError):
            ASR_batch.parse_extensions(" , ")

if __name__ == "__main__":
    unittest.main()
