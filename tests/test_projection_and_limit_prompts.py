from backend.agents.sql_generator import (
    SQL_GENERATOR_SYSTEM_PROMPT,
)

from backend.agents.semantic_validator import (
    SEMANTIC_VALIDATOR_SYSTEM_PROMPT,
)

from backend.agents.answer_agent import (
    ANSWER_SYSTEM_PROMPT,
)


def test_generator_restricts_result_columns():

    assert (
        "SELECT sonuç sütunlarını kullanıcının istediği bilgilerle sınırlandır"
        in SQL_GENERATOR_SYSTEM_PROMPT
    )


def test_generator_excludes_unnecessary_helper_columns():

    assert (
        "yardımcı sütunları gereksiz yere SELECT listesine ekleme"
        in SQL_GENERATOR_SYSTEM_PROMPT
    )


def test_generator_preserves_requested_columns():

    assert (
        "Kullanıcının açıkça istediği tüm sonuç sütunlarını koru"
        in SQL_GENERATOR_SYSTEM_PROMPT
    )


def test_validator_checks_result_columns():

    assert (
        "SELECT listesi ile query_result columns alanını"
        in SEMANTIC_VALIDATOR_SYSTEM_PROMPT
    )


def test_validator_requires_projection_revision():

    assert (
        "gereksiz sütunların fazla olması durumunda revise_sql"
        in SEMANTIC_VALIDATOR_SYSTEM_PROMPT
    )


def test_answer_distinguishes_limit_and_truncation():

    assert (
        "SQL sorgusundaki LIMIT ile uygulama tarafından yapılan truncation farklı durumlardır"
        in ANSWER_SYSTEM_PROMPT
    )


def test_answer_prevents_false_completeness_claims():

    assert (
        "LIMIT uygulanmış sonuçlardan başka kayıt bulunmadığı sonucunu çıkarma"
        in ANSWER_SYSTEM_PROMPT
    )


def test_answer_handles_top_n_results():

    assert (
        "İlk N, en yüksek N veya en düşük N sorgularını tüm veri seti olarak tanımlama"
        in ANSWER_SYSTEM_PROMPT
    )
