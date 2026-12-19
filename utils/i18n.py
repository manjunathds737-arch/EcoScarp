"""
Internationalization (i18n) module for EcoScrap.
Provides bilingual support: English ('en', default) and Kannada ('kn', ಕನ್ನಡ).
"""

import os
import json
import logging
from flask import Blueprint, session, request, redirect, url_for, g, Response

logger = logging.getLogger(__name__)

SUPPORTED_LANGUAGES = ('en', 'kn')
DEFAULT_LANGUAGE = 'en'

# Global dictionary & pre-serialized JS bundle cache for loaded translations
_TRANSLATIONS = {'en': {}, 'kn': {}}
_JS_BUNDLE_CACHE = {}
_BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_TRANSLATIONS_DIR = os.path.join(_BASE_DIR, 'translations')


def load_translations():
    """Load translation JSON files from translations/ directory and warm JS bundle cache."""
    global _TRANSLATIONS, _JS_BUNDLE_CACHE
    _JS_BUNDLE_CACHE = {}
    for lang in SUPPORTED_LANGUAGES:
        file_path = os.path.join(_TRANSLATIONS_DIR, f"{lang}.json")
        if os.path.exists(file_path):
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    _TRANSLATIONS[lang] = json.load(f)
                logger.info(f"Loaded {len(_TRANSLATIONS[lang])} translations for '{lang}'")
            except Exception as e:
                logger.error(f"Failed to load translations for '{lang}': {e}")
                _TRANSLATIONS[lang] = {}
        else:
            logger.warning(f"Translation file not found: {file_path}")
            _TRANSLATIONS[lang] = {}


def get_current_language():
    """
    Determine current active language.
    Priority:
    1. Cookie ('lang') - persistent across browser sessions and logouts
    2. Flask session ('lang') - fallback if cookies disabled
    3. Fallback: 'en'
    """
    try:
        # Check cookie first for persistence across restarts/logouts
        lang = request.cookies.get('lang')
        if lang in SUPPORTED_LANGUAGES:
            session['lang'] = lang
            return lang

        # Check session next
        lang = session.get('lang')
        if lang in SUPPORTED_LANGUAGES:
            return lang
    except Exception:
        pass

    return DEFAULT_LANGUAGE


def translate(key, lang=None, **kwargs):
    """
    Translate a key into target language (defaults to active request language).
    Falls back to English if key is missing in Kannada, then falls back to key itself.
    """
    if not key:
        return ""

    if not _TRANSLATIONS['en'] and not _TRANSLATIONS['kn']:
        load_translations()

    if lang is None:
        lang = getattr(g, 'lang', None) or get_current_language()

    if not isinstance(key, str):
        key = str(key)

    # 1. Lookup in selected language (exact, stripped, normalized)
    dict_lang = _TRANSLATIONS.get(lang, {})
    text = dict_lang.get(key)
    if text is None or text == "":
        stripped = key.strip()
        text = dict_lang.get(stripped)
    if text is None or text == "":
        norm = " ".join(key.split())
        text = dict_lang.get(norm)

    # 2. Fallback to English if missing in Kannada
    if (text is None or text == "") and lang != DEFAULT_LANGUAGE:
        dict_en = _TRANSLATIONS.get(DEFAULT_LANGUAGE, {})
        text = dict_en.get(key)
        if text is None or text == "":
            text = dict_en.get(key.strip())
        if text is None or text == "":
            text = dict_en.get(" ".join(key.split()))

    # 3. Fallback to raw key if missing in English dictionary
    if text is None or text == "":
        text = key

    # Format interpolation kwargs if provided
    if kwargs:
        try:
            return text.format(**kwargs)
        except Exception:
            return text

    return text


# Aliases
_ = translate
t = translate


def get_all_translations_for_js(lang=None):
    """Return dictionary of translations for client-side JavaScript."""
    if not _TRANSLATIONS['en'] and not _TRANSLATIONS['kn']:
        load_translations()

    if lang is None:
        lang = getattr(g, 'lang', None) or get_current_language()

    if lang not in SUPPORTED_LANGUAGES:
        lang = DEFAULT_LANGUAGE

    # Base on English first, then overwrite with language-specific
    combined = dict(_TRANSLATIONS.get(DEFAULT_LANGUAGE, {}))
    combined.update(_TRANSLATIONS.get(lang, {}))
    return combined


# Blueprint for language switching
language_bp = Blueprint('language', __name__)


@language_bp.route('/i18n/<lang>.js')
def js_translations(lang):
    """Serve pre-serialized translation bundle as cacheable JS (eliminates 50-94KB inline bloat per HTML page)."""
    if lang not in SUPPORTED_LANGUAGES:
        lang = DEFAULT_LANGUAGE
    if lang not in _JS_BUNDLE_CACHE:
        trans_json = json.dumps(get_all_translations_for_js(lang), ensure_ascii=False)
        _JS_BUNDLE_CACHE[lang] = (
            f"window.CURRENT_LANG = {json.dumps(lang)};\n"
            f"window.TRANSLATIONS = {trans_json};\n"
            "function t(key, defaultVal) {\n"
            "  if (window.TRANSLATIONS && window.TRANSLATIONS[key] !== undefined) {\n"
            "    return window.TRANSLATIONS[key];\n"
            "  }\n"
            "  return defaultVal !== undefined ? defaultVal : key;\n"
            "}\n"
        )
    resp = Response(_JS_BUNDLE_CACHE[lang], mimetype='application/javascript; charset=utf-8')
    resp.headers['Cache-Control'] = 'public, max-age=86400'
    return resp


@language_bp.route('/set-language/<lang>')
def set_language(lang):
    """
    Switch active language instantly.
    Saves to session and sets a 1-year persistent cookie.
    Redirects back to previous page safely.
    """
    if lang not in SUPPORTED_LANGUAGES:
        lang = DEFAULT_LANGUAGE

    session['lang'] = lang

    # Determine safe redirect target
    next_url = request.args.get('next')
    if not next_url:
        next_url = request.referrer

    if not next_url or not next_url.startswith('/'):
        next_url = url_for('main.index')

    resp = redirect(next_url)
    resp.set_cookie(
        'lang',
        lang,
        max_age=365 * 24 * 60 * 60,  # 1 year
        path='/',
        samesite='Lax'
    )
    return resp


class CurrentLang(str):
    """String subclass that is also callable, handling both {{ current_lang }} and {{ current_lang() }}."""
    def __call__(self):
        return str(self)


def init_app(app):
    """Initialize bilingual system with Flask application."""
    load_translations()

    # Register switch route
    app.register_blueprint(language_bp)

    @app.before_request
    def set_request_language():
        g.lang = get_current_language()

    @app.context_processor
    def inject_i18n_context():
        lang = getattr(g, 'lang', DEFAULT_LANGUAGE)
        cl = CurrentLang(lang)
        return {
            'current_lang': cl,
            'supported_languages': SUPPORTED_LANGUAGES,
            't': lambda key, **kwargs: translate(key, lang=lang, **kwargs),
            '_': lambda key, **kwargs: translate(key, lang=lang, **kwargs),
            'js_translations': get_all_translations_for_js(lang),
        }

    # Also register in Jinja globals directly
    app.jinja_env.globals['t'] = lambda key, **kwargs: translate(key, lang=getattr(g, 'lang', DEFAULT_LANGUAGE), **kwargs)
    app.jinja_env.globals['_'] = app.jinja_env.globals['t']
    app.jinja_env.globals['get_current_lang'] = lambda: getattr(g, 'lang', DEFAULT_LANGUAGE)
