import tempfile
import unittest
import json
from contextlib import redirect_stdout
from io import StringIO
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

    def test_batch_positional_language_after_source(self):
        raw = ['--thread', '14', str(self.root), 'English']
        args = ASR_batch.build_parser().parse_args(ASR_batch.normalize_position_language(raw))
        self.assertEqual(args.workflow_thread, 14)
        self.assertEqual(args.sources, [str(self.root)])
        self.assertEqual(args.language, 'English')

    def test_batch_positional_language_before_trailing_options(self):
        raw = [str(self.root), 'Japanese', '--recursive', '--thread', '8']
        args = ASR_batch.build_parser().parse_args(ASR_batch.normalize_position_language(raw))
        self.assertEqual(args.sources, [str(self.root)])
        self.assertEqual(args.language, 'Japanese')
        self.assertTrue(args.recursive)
        self.assertEqual(args.workflow_thread, 8)

    def test_batch_positional_language_multiple_sources(self):
        raw = [str(self.root), str(self.root / '*.mkv'), 'English']
        args = ASR_batch.build_parser().parse_args(ASR_batch.normalize_position_language(raw))
        self.assertEqual(args.sources, [str(self.root), str(self.root / '*.mkv')])
        self.assertEqual(args.language, 'English')

    def test_existing_language_named_directory_is_kept_as_source(self):
        named = self.root / 'English'
        named.mkdir()
        raw = [str(named)]
        self.assertEqual(ASR_batch.normalize_position_language(raw), raw)

    def test_report_dir_value_is_not_mistaken_for_language(self):
        raw = ['--report-dir', 'English', str(self.root)]
        self.assertEqual(ASR_batch.normalize_position_language(raw), raw)

    def test_positional_and_option_language_cannot_be_mixed(self):
        raw = [str(self.root), 'English', '--language', 'Japanese']
        with self.assertRaises(ValueError):
            ASR_batch.normalize_position_language(raw)


    def test_workflow_entry_routes_two_wildcard_sources_and_positional_language(self):
        raw = ['--thread', '14', r'D:\\Videos\\*.mkv', r'E:\\Archive\\*.mp4', 'English']
        routed = ASR_workflow._route_multi_source_batch(raw)
        self.assertEqual(routed, ['--thread', '14', r'D:\\Videos\\*.mkv', r'E:\\Archive\\*.mp4', 'English'])

    def test_workflow_entry_routes_multiple_sources_with_language_option(self):
        raw = ['--thread', '14', r'D:\\Videos\\*.mkv', r'E:\\Archive\\*.mp4',
               '--language', 'English']
        routed = ASR_workflow._route_multi_source_batch(raw)
        self.assertEqual(routed, ['--thread', '14', '--language', 'English',
                                  r'D:\\Videos\\*.mkv', r'E:\\Archive\\*.mp4'])

    def test_workflow_entry_routes_single_wildcard_as_batch(self):
        raw = [r'D:\\Videos\\*.mkv', 'English']
        self.assertEqual(ASR_workflow._route_multi_source_batch(raw),
                         [r'D:\\Videos\\*.mkv', 'English'])

    def test_workflow_entry_preserves_single_file_mode(self):
        media = str(self.root / 'a.mkv')
        self.assertIsNone(ASR_workflow._route_multi_source_batch([media, 'English', '--thread', '14']))

    def test_workflow_entry_preserves_existing_bracketed_filename_as_single_file(self):
        media = self.root / 'Family Sinners - Dante Colleucking Him [16542716].mp4'
        media.write_text('test-media')
        self.assertIsNone(
            ASR_workflow._route_multi_source_batch([str(media), 'English', '--thread', '14'])
        )

    def test_workflow_entry_preserves_bracketed_filename_with_language_option(self):
        media = self.root / 'Episode [16542716].mkv'
        media.write_text('test-media')
        self.assertIsNone(
            ASR_workflow._route_multi_source_batch([str(media), '--language', 'English', '--thread', '14'])
        )

    def test_workflow_entry_forwards_single_file_options_to_each_batch_item(self):
        raw = ['--thread', '14', r'D:\\Videos\\*.mkv', r'E:\\Archive\\*.mp4',
               'English', '--rumble', 'off', '--translation', 'on']
        self.assertEqual(
            ASR_workflow._route_multi_source_batch(raw),
            ['--thread', '14', r'D:\\Videos\\*.mkv', r'E:\\Archive\\*.mp4',
             'English', '--', '--rumble', 'off', '--translation', 'on']
        )

    def test_workflow_entry_routes_existing_directory_as_batch(self):
        raw = [str(self.root), 'English']
        self.assertEqual(ASR_workflow._route_multi_source_batch(raw),
                         [str(self.root), 'English'])

    def test_workflow_entry_exact_multi_wildcard_command_dry_run(self):
        left = self.root / 'left'
        right = self.root / 'right'
        left.mkdir()
        right.mkdir()
        (left / 'one.mkv').write_text('one')
        (right / 'two.mp4').write_text('two')
        raw = ['--thread', '14', str(left / '*.mkv'), str(right / '*.mp4'),
               'English', '--dry-run']
        output = StringIO()
        with redirect_stdout(output):
            rc = ASR_workflow.main(raw)
        self.assertEqual(rc, 0)
        rendered = output.getvalue()
        self.assertIn('one.mkv', rendered)
        self.assertIn('two.mp4', rendered)
        self.assertIn('共 2 个文件', rendered)
        self.assertIn('Dry-run 完成', rendered)

    def test_batch_preflight_reports_all_missing_dependencies_before_launch(self):
        config = self.root / 'ASR_config.json'
        config.write_text(json.dumps({
            'crispasr_home': str(self.root / 'missing-crisp'),
            'llama_exe': str(self.root / 'missing-llama.exe'),
            'models': {
                'parakeet': str(self.root / 'missing-parakeet.gguf'),
                'vad': str(self.root / 'missing-vad.bin'),
                'rumble': str(self.root / 'missing-rumble.gguf'),
                'translation': str(self.root / 'missing-translation.gguf')
            }
        }), encoding='utf-8')
        media = self.root / 'input.mkv'
        media.write_text('media')
        old_config = ASR_workflow.CONFIG_PATH
        try:
            ASR_workflow.CONFIG_PATH = config
            result = ASR_batch.inspect_batch_dependencies(
                [media], 'English', ['--thread', '14']
            )
        finally:
            ASR_workflow.CONFIG_PATH = old_config
        self.assertEqual(result['config_status'], 'ok')
        self.assertEqual(len(result['missing']), 7)
        self.assertIn(str(self.root / 'missing-crisp' / 'crispasr.exe'), result['missing'])
        self.assertIn(str(self.root / 'missing-llama.exe'), result['missing'])

    def test_batch_preflight_detects_invalid_json_config(self):
        config = self.root / 'ASR_config.json'
        config.write_text('{ invalid json', encoding='utf-8')
        media = self.root / 'input.mkv'
        media.write_text('media')
        old_config = ASR_workflow.CONFIG_PATH
        try:
            ASR_workflow.CONFIG_PATH = config
            result = ASR_batch.inspect_batch_dependencies([media], 'English', [])
        finally:
            ASR_workflow.CONFIG_PATH = old_config
        self.assertEqual(result['config_status'], 'invalid')
        self.assertIn('ASR_config.json 格式错误', result['argument_error'])

    def test_batch_preflight_passes_when_configured_dependencies_exist(self):
        crisp = self.root / 'crisp'
        models = crisp / 'models'
        models.mkdir(parents=True)
        llama = self.root / 'llama.exe'
        required = {
            'crispasr.exe': crisp / 'crispasr.exe',
            'parakeet': models / 'parakeet.gguf',
            'vad': models / 'vad.bin',
        }
        for path in required.values():
            path.write_text('stub', encoding='utf-8')
        llama.write_text('stub', encoding='utf-8')
        config = self.root / 'ASR_config.json'
        config.write_text(json.dumps({
            'crispasr_home': str(crisp),
            'llama_exe': str(llama),
            'models': {
                'parakeet': str(required['parakeet']),
                'vad': str(required['vad'])
            }
        }), encoding='utf-8')
        media = self.root / 'input.mkv'
        media.write_text('media')
        old_config = ASR_workflow.CONFIG_PATH
        try:
            ASR_workflow.CONFIG_PATH = config
            result = ASR_batch.inspect_batch_dependencies(
                [media], 'English', ['--rumble', 'off', '--translation', 'off']
            )
        finally:
            ASR_workflow.CONFIG_PATH = old_config
        self.assertEqual(result['config_status'], 'ok')
        self.assertEqual(result['missing'], [])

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