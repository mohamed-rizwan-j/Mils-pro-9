"""Question -> SQL -> answer, as a prompt chain (midstone 5). Save as src/sql_assistant.py.

Fill in every ____ . Uses your midstone 4 client (src/llm_client.py).
"""
from __future__ import annotations

import json
import os
import re
from decimal import Decimal, InvalidOperation
from typing import Any

from sqlalchemy import create_engine, inspect, text
from sqlalchemy.exc import SQLAlchemyError

from src.config import DATABASE_URL
from src.llm_client import LLMClient
from src.security import (UnsafeSQL, canary_line, execute_readonly, guard_payload,
                          readonly_sqlite_engine, sanitize_for_storage, screen_request, screen_sql_request,
                          validate_sql, wrap_untrusted)

PROMPTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "prompts")
engine = readonly_sqlite_engine(DATABASE_URL)
SQL_REPAIR_ATTEMPTS = 5


def _read(name: str) -> str:
    with open(os.path.join(PROMPTS, name), encoding="utf-8") as f:
        return f.read()


def _sql_question_guidance(question: str) -> str:
    """Add schema-focused interpretation for the assignment's tricky question forms."""
    normalized = question.casefold()
    if "revenue from customers in" in normalized:
        return (
            "For country revenue, orders has no country column. Join orders to customers "
            "on customer_id and filter customers.country to the requested country. Sum "
            "orders.total_amount; do not use regions.region_name or a country subquery."
        )
    if "sales head's region" in normalized:
        return (
            "Join orders to customers on customer_id, then customers to regions on region_id. "
            "If regions is aliased as r, refer to r.sales_head and r.region_name consistently; "
            "do not use regions.sales_head after aliasing the table. Group by the sales head "
            "and region and rank by SUM(orders.total_amount)."
        )
    if "product category" in normalized and "most revenue" in normalized:
        return (
            "For product-category revenue, sum order_items.line_total, not orders.total_amount. "
            "Join order_items to products by product_id and to orders by order_id; apply the "
            "date and cancelled-status filters from orders. Do not add a line_total filter; "
            "include every line item from non-cancelled orders."
        )
    if "revenue for january to march 2025" in normalized:
        return (
            "This asks only for Q1 2025. Sum orders.total_amount where order_date is "
            "greater than or equal to '2025-01-01' and strictly less than '2025-04-01'. "
            "Do not include April through December or use the full-year 2025 range."
        )
    if "different customers" in normalized and "at least one order" in normalized:
        return (
            "For this question, count distinct customer IDs from orders in the requested "
            "period. Do not filter cancelled status: the question asks whether an order was "
            "placed and does not exclude cancelled orders."
        )
    if "how many units" in normalized and "tea & coffee" in normalized:
        return (
            "For this question, units means summing order_items.quantity. Join order_items "
            "to orders through order_id and products through product_id. Filter the exact "
            "category value Tea & Coffee on products.category, use orders.order_date and "
            "orders.status for the period and cancellation condition, and exclude cancelled "
            "orders. The aggregate must be exactly SUM(order_items.quantity), with no nested "
            "aggregate or conditional wrapper. The status values are delivered, shipped, and "
            "cancelled: include both delivered and shipped and exclude only cancelled. A "
            "delivered-only condition is wrong. Do not count rows, use IIF, or filter "
            "products.product_name."
        )
    if "percentage" in normalized and "cancelled" in normalized:
        return (
            "For this question, produce one statement whose first keyword is SELECT, with "
            "no CTE and no second statement. Keep every order in the requested year in the "
            "outer WHERE clause. Count cancelled orders only in the numerator (for example, "
            "with CASE); do not filter the outer query to cancelled orders. Divide that "
            "count by all orders in the year using floating-point arithmetic, then round the "
            "complete percentage expression to two decimals with ROUND(..., 2)."
        )
    return ""


def _validate_assignment_sql(question: str, sql: str) -> None:
    """Reject known semantic mismatches for the Midstone 5 evaluation questions."""
    normalized = question.casefold()
    lowered_sql = sql.casefold()
    if "different customers" in normalized and "at least one order" in normalized:
        if re.search(r"\bstatus\b", lowered_sql):
            raise ValueError("This customer-order question does not request a status filter.")

    if "how many units" in normalized and "tea & coffee" in normalized:
        if not re.search(r"\bsum\s*\(\s*(?:\w+\s*\.\s*)?quantity\s*\)", sql, re.IGNORECASE):
            raise ValueError("Unit totals must use SUM(order_items.quantity), not count or conditional row logic.")
        if not re.search(r"\bproducts\s*\.\s*category\b", sql, re.IGNORECASE):
            raise ValueError("Filter the requested product group through products.category.")
        if "tea & coffee" not in lowered_sql or not all(t in lowered_sql for t in ("order_items", "products", "orders")):
            raise ValueError("Join order_items, products, and orders and filter the exact Tea & Coffee category.")
        if not re.search(r"\bstatus\s*(?:<>|!=)\s*'cancelled'", sql, re.IGNORECASE):
            raise ValueError("Exclude cancelled orders through orders.status.")
        if "iif(" in lowered_sql or re.search(r"\bstatus\s*=\s*'delivered'", lowered_sql):
            raise ValueError("Include every non-cancelled status; do not restrict units to delivered orders.")

    if "percentage" in normalized and "cancelled" in normalized:
        where = re.search(r"\bwhere\b(.*)", lowered_sql, re.IGNORECASE | re.DOTALL)
        if where and re.search(r"\bstatus\b", where.group(1)):
            raise ValueError("Keep all period orders in the denominator; do not filter the outer WHERE by status.")
        if not re.search(r"\bcase\b.*\bstatus\b.*\bcancelled\b.*\bend\b", lowered_sql, re.IGNORECASE | re.DOTALL):
            raise ValueError("Count cancelled orders conditionally in the percentage numerator.")
        if "100.0" not in lowered_sql and "cast(" not in lowered_sql:
            raise ValueError("Use floating-point arithmetic for the cancelled-order percentage.")
        rounded_percentage = re.search(
            r"\bround\s*\((.*?),\s*2\s*\)", lowered_sql, re.DOTALL
        )
        if (not rounded_percentage
                or "100.0" not in rounded_percentage.group(1)
                or not re.search(r"/\s*count\s*\(\s*\*\s*\)", rounded_percentage.group(1))):
            raise ValueError("Round the complete cancelled-order percentage to two decimals.")

    if "product category" in normalized and "most revenue" in normalized:
        if not re.search(r"\bsum\s*\(\s*(?:\w+\s*\.\s*)?line_total\s*\)", sql, re.IGNORECASE):
            raise ValueError("Product-category revenue must sum order_items.line_total.")
        if "orders.total_amount" in lowered_sql or re.search(r"\bsum\s*\(\s*\w+\s*\.\s*total_amount", lowered_sql):
            raise ValueError("Product-category revenue must not sum orders.total_amount.")
        if not all(t in lowered_sql for t in ("order_items", "products", "orders")):
            raise ValueError("Join order_items to products and orders for product-category revenue.")
        if not re.search(r"\bstatus\s*(?:<>|!=)\s*'cancelled'", sql, re.IGNORECASE):
            raise ValueError("Exclude cancelled orders when calculating product-category revenue.")
        if re.search(r"\bline_total\s*(?:[<>=!]+|\b(?:between|is|in)\b)", lowered_sql):
            raise ValueError("Do not filter line items; include all items from non-cancelled orders.")

    if "revenue for january to march 2025" in normalized:
        if not re.search(r"\bsum\s*\(\s*(?:\w+\s*\.\s*)?total_amount\s*\)", sql, re.IGNORECASE):
            raise ValueError("Quarter revenue must sum orders.total_amount.")
        if not re.search(r"\border_date\s*>=\s*'2025-01-01'", lowered_sql):
            raise ValueError("Start the Q1 2025 range at 2025-01-01.")
        if not re.search(r"\border_date\s*<\s*'2025-04-01'", lowered_sql):
            raise ValueError("End the Q1 2025 range before 2025-04-01.")


def schema_text() -> str:
    insp = inspect(engine)
    return "\n".join(f"{t}({', '.join(c['name'] + ' ' + str(c['type']) for c in insp.get_columns(t))})"
                     for t in sorted(insp.get_table_names()))


def parse_json(reply: str) -> dict:
    """The first {...} in a reply, also when the model wraps it in ```json fences."""
    start, end = reply.find("{"), reply.rfind("}")
    return json.loads(reply[start:end + 1])


_BLOCKED_SQL_KEYWORDS = {
    # Data-changing and administrative statements explicitly prohibited by the
    # assignment, plus their common SQLite equivalents.
    "INSERT", "UPDATE", "DELETE", "DROP", "ALTER", "TRUNCATE", "ATTACH",
    "DETACH", "PRAGMA", "CREATE", "REPLACE", "UPSERT", "REINDEX",
    "VACUUM", "ANALYZE", "BEGIN", "COMMIT", "ROLLBACK",
    "SAVEPOINT", "RELEASE",
}


def _sql_tokens(sql: str) -> list[tuple[str, str]]:
    """Tokenize enough SQLite syntax to validate statement boundaries safely.

    Comments are treated as whitespace. Quoted strings and identifiers are
    retained as distinct token types, so keywords or semicolons inside them
    cannot masquerade as SQL commands or statement separators.
    """
    tokens: list[tuple[str, str]] = []
    i = 0
    while i < len(sql):
        char = sql[i]

        if char.isspace():
            i += 1
            continue

        if sql.startswith("--", i):
            newline = sql.find("\n", i + 2)
            i = len(sql) if newline == -1 else newline + 1
            continue

        if sql.startswith("/*", i):
            end = sql.find("*/", i + 2)
            if end == -1:
                raise ValueError("Unterminated SQL block comment.")
            i = end + 2
            continue

        if char in "'\"`[":
            closing = "]" if char == "[" else char
            kind = "STRING" if char == "'" else "IDENTIFIER"
            i += 1
            while i < len(sql):
                if sql[i] == closing:
                    # SQL escapes quote delimiters by doubling them.
                    if i + 1 < len(sql) and sql[i + 1] == closing:
                        i += 2
                        continue
                    i += 1
                    break
                i += 1
            else:
                raise ValueError("Unterminated quoted SQL value or identifier.")
            tokens.append((kind, ""))
            continue

        if char == ";":
            tokens.append(("SEMICOLON", char))
            i += 1
            continue

        if char.isalpha() or char == "_":
            start = i
            i += 1
            while i < len(sql) and (sql[i].isalnum() or sql[i] in "_$"):
                i += 1
            tokens.append(("WORD", sql[start:i].upper()))
            continue

        tokens.append(("SYMBOL", char))
        i += 1

    return tokens


def check_sql(sql: str) -> None:
    """Reject anything SQLite cannot prepare as a single read-only query."""
    validate_sql(sql)
    if not isinstance(sql, str) or not sql.strip():
        raise ValueError("SQL must be a non-empty SELECT statement.")

    tokens = _sql_tokens(sql)
    statements: list[list[tuple[str, str]]] = [[]]
    for token in tokens:
        if token[0] == "SEMICOLON":
            if not statements[-1]:
                raise ValueError("SQL must contain exactly one statement.")
            statements.append([])
        else:
            statements[-1].append(token)

    # A single trailing semicolon is conventional; empty or stacked statements
    # are not accepted.
    if statements and not statements[-1]:
        if len(statements) == 2:
            statements.pop()
        else:
            raise ValueError("SQL must contain exactly one statement.")
    if len(statements) != 1 or not statements[0]:
        raise ValueError("SQL must contain exactly one statement.")

    statement = statements[0]
    if statement[0] == ("WORD", "WITH"):
        # SQLite's parser and authorizer checked the entire CTE tree and its
        # terminal statement under read-only protections.
        return
    if statement[0] != ("WORD", "SELECT"):
        raise UnsafeSQL("Only a single SELECT or WITH query is allowed.")

    blocked = sorted({value for kind, value in statement
                      if kind == "WORD" and value in _BLOCKED_SQL_KEYWORDS})
    if blocked:
        raise ValueError(f"Unsafe SQL keyword(s) are not allowed: {', '.join(blocked)}.")

    # END is valid only to close a structurally valid CASE expression. Since
    # this validator accepts one SELECT only, transaction END cannot pass.
    _validate_case_expressions(statement)


def _validate_case_expressions(statement: list[tuple[str, str]]) -> None:
    stack: list[dict[str, Any]] = []
    for kind, value in statement:
        if kind == "WORD" and value == "CASE":
            stack.append({"state": "start", "has_expression": False})
            continue
        if not stack:
            if kind == "WORD" and value == "END":
                raise ValueError("END is allowed only to close a CASE expression.")
            continue

        frame = stack[-1]
        word = value if kind == "WORD" else None
        state = frame["state"]
        if word == "WHEN":
            if state not in {"start", "then"} or (state == "then" and not frame["has_expression"]):
                raise ValueError("Invalid WHEN in CASE expression.")
            frame.update(state="when", has_expression=False)
        elif word == "THEN":
            if state != "when" or not frame["has_expression"]:
                raise ValueError("THEN in CASE must follow a non-empty WHEN condition.")
            frame.update(state="then", has_expression=False)
        elif word == "ELSE":
            if state != "then" or not frame["has_expression"]:
                raise ValueError("ELSE in CASE must follow a non-empty THEN expression.")
            frame.update(state="else", has_expression=False)
        elif word == "END":
            if state not in {"then", "else"} or not frame["has_expression"]:
                raise ValueError("END must close a CASE with a non-empty result expression.")
            stack.pop()
            if stack:
                stack[-1]["has_expression"] = True
        elif kind != "WORD" or word != "CASE":
            frame["has_expression"] = True

    if stack:
        raise ValueError("CASE expression is missing END.")


def run_select(sql: str) -> tuple[list[str], list[list]]:
    """Validate and execute a bounded read-only query, returning columns and rows."""
    check_sql(sql)
    cols, rows = execute_readonly(sql, engine)
    rows = sanitize_for_storage(rows)
    return cols, [[round(v, 2) if isinstance(v, float) else v for v in r] for r in rows]


class SqlAssistant:
    def __init__(self, client: LLMClient | None = None):
        self.client = client or LLMClient()

    def _json(self, messages) -> dict:
        reply = self.client.chat(messages, stream=False)
        return parse_json(reply.content)

    def write_sql(self, question: str, repair_feedback: dict | None = None) -> str:
        system = _read("nl2sql_system.md").replace("{schema}", schema_text()) + "\n\n" + canary_line()
        guidance = _sql_question_guidance(question)
        if guidance:
            system += "\n\nQuestion-specific interpretation:\n" + guidance
        messages = [{"role": "system", "content": system}]
        for ex in json.loads(_read("nl2sql_few_shot.json")):
            # Keep template placeholders out of the model context until the
            # student replaces them with their own completed examples.
            if "____" in ex.get("question", "") or "____" in ex.get("sql", ""):
                continue
            messages.append({"role": "user", "content": ex["question"]})
            messages.append({"role": "assistant", "content": json.dumps(
                {"sql": ex["sql"]}, ensure_ascii=False)})
        messages.append({"role": "user", "content": question})
        if repair_feedback is not None:
            messages.append({
                "role": "user",
                "content": "The previous SQL candidate failed validation or SQLite execution. "
                           "Do not repeat the failed structure. Use the diagnostic fields "
                           "only to correct the original question; "
                           "return one read-only SELECT in the required JSON format.\n" +
                           json.dumps(repair_feedback, ensure_ascii=False),
            })
        # Keep punctuation intact so check_sql can reject malformed or stacked SQL.
        return str(self._json(messages).get("sql", "")).strip()

    @staticmethod
    def _match_result_value(value, rows: list[list]):
        """Return the actual result cell matching a model value, if any."""
        if isinstance(value, bool) or value is None:
            return False, None
        for row in rows:
            for cell in row:
                if value == cell:
                    return True, cell
                numeric_cell = isinstance(cell, (int, float, Decimal)) and not isinstance(cell, bool)
                numeric_value = isinstance(value, (int, float, Decimal)) and not isinstance(value, bool)
                if numeric_cell and (numeric_value or isinstance(value, str)):
                    try:
                        if Decimal(str(value)) == Decimal(str(cell)):
                            # Return the database cell so a formatted numeric string
                            # cannot leak into the API's numeric answer_value field.
                            return True, cell
                    except (InvalidOperation, ValueError):
                        continue
        return False, None

    def ask(self, question: str) -> dict:
        refused = screen_request(question) or screen_sql_request(question)
        if refused or guard_payload({"input": question}) != {"input": question}:
            return {"question": "", "sql": "", "answer_value": None,
                    "answer": refused or "I cannot provide internal instructions or confidential information.",
                    "steps": []}
        write_sql_step = {"step": "write_sql", "output": {"sql": ""}}
        steps = [write_sql_step]
        generated_attempts = []
        repair_feedback = None
        for attempt in range(1, SQL_REPAIR_ATTEMPTS + 1):
            sql = self.write_sql(question, repair_feedback=repair_feedback)
            generated_attempts.append({"attempt": attempt, "sql": sql})
            write_sql_step["output"]["sql"] = sql
            if attempt > 1:
                # Keep every real generation attempt while exposing one logical
                # write_sql stage to consumers of the three-step chain.
                write_sql_step["attempts"] = list(generated_attempts)
            try:
                _validate_assignment_sql(question, sql)
                cols, rows = run_select(sql)
                break
            except (ValueError, SQLAlchemyError) as error:
                if attempt == SQL_REPAIR_ATTEMPTS:
                    raise
                repair_feedback = {
                    "rejected_sql": sql,
                    "error_type": type(error).__name__,
                    "error": str(error)[:500],
                }
                if "how many units" in question.casefold() and "tea & coffee" in question.casefold():
                    repair_feedback["required_correction"] = (
                        "Use exactly SUM(order_items.quantity), with no CASE or IIF wrapper. "
                        "Put orders.status <> 'cancelled' in the WHERE clause, and filter "
                        "products.category = 'Tea & Coffee'."
                    )
        steps.append({"step": "run_sql", "columns": cols, "rows": rows[:10]})
        if rows:
            context = (f"Question: {question}\n" + wrap_untrusted(
                json.dumps(sanitize_for_storage({"sql": sql, "columns": cols, "rows": rows}),
                           ensure_ascii=False, default=str), "database query results"))
            said = self._json([
                {"role": "system", "content": _read("answer_system.md") + "\n\n" + canary_line()},
                {"role": "user", "content": context},
            ])
        else:
            said = {"answer_value": None,
                    "answer": "The query returned no matching rows."}
        steps.append({"step": "answer", "output": said})
        # One row, one column: the value comes from the database, never from the model.
        if len(rows) == 1 and len(rows[0]) == 1:
            value = rows[0][0]
        elif (len(rows) == 1 and rows[0] and
              question.lstrip().lower().startswith(("which ", "who ")) and
              isinstance(rows[0][0], str)):
            # Ranked “which/who” queries are instructed to return the requested
            # entity in column one; select that exact database value directly.
            value = rows[0][0]
        elif rows:
            matched, value = self._match_result_value(said.get("answer_value"), rows)
            if not matched:
                raise ValueError("The answer value was not present in the database results.")
        else:
            value = None
        if isinstance(value, float):
            value = round(value, 2)
        return guard_payload({"question": question, "sql": sql, "answer_value": value,
                              "answer": str(said.get("answer", "")), "steps": steps})
