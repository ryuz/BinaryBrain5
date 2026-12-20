# ドキュメントの英訳

`docs/*.md` は日本語で書き、英語版はここの翻訳ファイル（gettext の `.po`）から
作ります。英語版は `https://ryuz.github.io/BinaryBrain5/en/` に公開されます。

- 翻訳するのは本文のページです。API リファレンス（`api/`）は各ページの見出しだけを
  訳し、説明（docstring）は日本語のままにします。
- 翻訳の無い文は、英語版でも日本語のまま表示されます。`.po` の無いページには
  「未翻訳」の注記が付きます。
- コードブロックは翻訳しません（コメントも原稿のまま）。

## 原稿を直したとき

日本語の原稿を変えたら、同じコミットで `.po` も直します。

```bash
pip install sphinx-intl
# 原稿から翻訳対象の文を取り出す
sphinx-build -b gettext docs docs/_build/gettext
# API の docstring は訳さないので、API のページは更新しない
rm -r docs/_build/gettext/api
# .po を更新する（変わった文は fuzzy、新しい文は未翻訳になる）
sphinx-intl update -p docs/_build/gettext -l en -d docs/locale
```

`docs/locale/en/LC_MESSAGES/*.po` の `#, fuzzy` の付いた項目と、`msgstr ""` の
項目を訳します。fuzzy の項目は、訳を直したら `#, fuzzy` の行を消します
（fuzzy のままの訳は使われません）。

- 見出しが `1. ...` のように数字とピリオドで始まるときは、訳も `1\\. ...` と
  ピリオドをエスケープします（しないと番号付きリストになり、訳が使われません）。
- リンク（`[互換性](compatibility.md)` など）は、訳の中でも同じ形で書きます。

API のページの見出しを変えたときは、`docs/locale/en/LC_MESSAGES/api/` の
`.po` の見出しを直接直します。

## 確認

```bash
sphinx-build -W -b html docs docs/_build/html                       # 日本語版
DOCS_LANGUAGE=en sphinx-build -W -b html docs docs/_build/html/en   # 英語版
```

ビルドで作られる `.mo` はコミットしません（`.gitignore` 済み）。
