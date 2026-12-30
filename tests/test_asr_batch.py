import tempfile
import unittest
from pathlib import Path
import ASR_batch
import ASR_workflow

class BatchDiscoveryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        (self.root / 'a.mkv').write_text('a')
        (self.root / 'b.mp4').write_text('b')
        (self.root / 'ignore.txt').write_text('x')
        (self.root / 'sub').mkdir()
        (self.root / 'sub' / 'c.mkv').write_text('c')
        (self.root / 'sub' / 'd.wav').write_text('d')

    def tearDown(self):
        self.temp.cleanup()

    def test_folder_non_recursive(self):
        files, missing = ASR_batch.collect_media_files([str(self.root)])
        self.assertEqual([p.name for p in files], ['a.mkv', 'b.mp4'])
        self.assertEqual(missing, [])

    def test_folder_recursive(self):
        files, _ = ASR_batch.collect_media_files([str(self.root)], recursive=True)
        self.assertEqual({p.name for p in files}, {'a.mkv', 'b.mp4', 'c.mkv', 'd.wav'})

    def test_wildcard(self):
        files, _ = ASR_batch.collect_media_files([str(self.root / 'a*.mkv')])
        self.assertEqual([p.name for p in files], ['a.mkv'])

    def test_recursive_wildcard(self):
        files, _ = ASR_batch.collect_media_files([str(self.root / '*.mkv')], recursive=True)
        self.assertEqual({p.name for p in files}, {'a.mkv', 'c.mkv'})

    def test_deduplicate_multiple_sources(self):
        files, _ = ASR_batch.collect_media_files([str(self.root), str(self.root / 'a.mkv'), str(self.root / '*.mkv')], recursive=True)
        self.assertEqual(len(files), 4)

    def test_custom_extensions(self):
        files, _ = ASR_batch.collect_media_files([str(self.root)], extensions=ASR_batch.parse_extensions('.wav'), recursive=True)
        self.assertEqual([p.name for p in files], ['d.wav'])

    def test_unmatched_source(self):
        files, missing = ASR_batch.collect_media_files([str(self.root / 'none*.mkv')])
        self.assertEqual(files, [])
        self.assertEqual(len(missing), 1)

    def test_language_aliases(self):
        self.assertEqual(ASR_batch.language_value('ja'), 'Japanese')
        self.assertEqual(ASR_batch.language_value('英语'), 'English')
        self.assertEqual(ASR_batch.language_value('ko'), 'Korean')

    def test_empty_extensions_rejected(self):
        with self.assertRaises(ValueError):
            ASR_batch.parse_extensions(' , ')

    def test_batch_thread_before_source(self):
        args = ASR_batch.build_parser().parse_args(['--thread', '14', str(self.root), '--language', 'english'])
        self.assertEqual(args.workflow_thread, 14)
        self.assertEqual(args.sources, [str(self.root)])
        self.assertEqual(args.language, 'English')

    def test_batch_thread_after_source(self):
        args = ASR_batch.build_parser().parse_args([str(self.root), '--language', 'english', '--thread', '14'])
        self.assertEqual(args.workflow_thread, 14)
        self.assertEqual(args.sources, [str(self.root)])

    def test_single_file_unified_language_option(self):
        args = ASR_workflow.build_parser().parse_args(['--thread', '14', str(self.root / 'a.mkv'), '--language', 'english'])
        self.assertEqual(args.threads, 14)
        self.assertIsNone(args.language)
        self.assertEqual(args.language_option, 'English')

    def test_single_file_legacy_positional_language(self):
        args = ASR_workflow.build_parser().parse_args([str(self.root / 'a.mkv'), 'English', '--thread', '14'])
        self.assertEqual(args.language, 'English')
        self.assertEqual(args.threads, 14)

if __name__ == '__main__':
    unittest.main()