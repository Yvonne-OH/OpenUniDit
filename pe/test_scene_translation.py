import unittest

from scene_translation import mask_scene, mask_unquoted, restore_scene, unquoted_text_cues


class SceneTranslationTests(unittest.TestCase):
    def test_chinese_headlines_restore_in_order_with_punctuation(self):
        _, spans = mask_scene('上方显示“赋能、激励与实现”，中央标题为“塑造未来领导者”，底部写着“2023年国际青年领导力会议”。')
        english = 'At the top: __PE_TEXT_0__. Center: __PE_TEXT_1__. Bottom: __PE_TEXT_2__.'
        self.assertEqual(restore_scene(english, spans),
                         'At the top: “赋能、激励与实现”. Center: “塑造未来领导者”. Bottom: “2023年国际青年领导力会议”.')

    def test_reject_missing_reordered_and_untranslated(self):
        _, spans = mask_scene('左边“欢迎”，右边“欢迎”。')
        for bad in ['A poster __PE_TEXT_0__', 'A poster __PE_TEXT_1__ __PE_TEXT_0__',
                    '左边 __PE_TEXT_0__ and __PE_TEXT_1__']:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                restore_scene(bad, spans)

    def test_exact_spacing_and_scene_language(self):
        self.assertIsNone(mask_scene('A sign reading “第一章书店：  欢迎！”'))
        _, spans = mask_scene('招牌写着“第一章书店：  欢迎！”')
        self.assertEqual(restore_scene('A sign reads __PE_TEXT_0__.', spans),
                         'A sign reads “第一章书店：  欢迎！”.')

    def test_descriptive_quotes_and_unquoted_lettering(self):
        self.assertEqual(mask_scene('采用“水彩”风格，海报标题为“音乐会”。')[1], ['音乐会'])
        prompt = '招牌上写着春日营业，旁边的门牌写着“欢迎”。'
        self.assertTrue(unquoted_text_cues(prompt))
        masked, spans = mask_scene(prompt)
        self.assertEqual(mask_unquoted(masked, spans, ['春日营业']),
                         ('招牌上写着__PE_TEXT_0__，旁边的门牌写着__PE_TEXT_1__。', ['春日营业', '欢迎']))
        with self.assertRaises(ValueError):
            mask_unquoted(masked, spans, ['春日大促'])


if __name__ == '__main__':
    unittest.main()
