"""
forge/tools/registry.py
------------------------
Tool Registry: manages all available tools and selects only what a brief needs.

Tool selection uses keyword matching + cosine similarity between
tool descriptions and requirements doc topics.
Factories that attach ALL tools are defective — this prevents that.
"""
from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from forge.models import RequirementsDoc

logger = logging.getLogger(__name__)

# ── Base Tool ─────────────────────────────────────────────────────────────────


@dataclass
class Tool(ABC):
    name: str
    description: str
    trigger_keywords: list[str] = field(default_factory=list)

    @abstractmethod
    def invoke(self, query: str) -> str:
        """Execute the tool and return a string result."""

    def should_invoke(self, query: str) -> bool:
        """Check if the tool is relevant to this query (keyword heuristic)."""
        query_lower = query.lower()
        return any(kw in query_lower for kw in self.trigger_keywords)


# ── Tool Implementations ──────────────────────────────────────────────────────


@dataclass
class CSVLookupTool(Tool):
    csv_path: str = ""
    name: str = "csv_lookup"
    description: str = (
        "Look up data from tabular CSV files such as catalogues, "
        "inventory lists, price tables, or supplier data."
    )
    trigger_keywords: list[str] = field(
        default_factory=lambda: [
            "price", "cost", "catalogue", "catalog", "inventory",
            "stock", "item", "part", "sku", "quantity", "supplier",
            "table", "list", "record",
        ]
    )

    def invoke(self, query: str) -> str:
        if not self.csv_path:
            return "No CSV file configured for lookup."
        try:
            import pandas as pd
            df = pd.read_csv(self.csv_path, dtype=str).fillna("")
            # Simple keyword search across all string columns
            results = []
            query_words = query.lower().split()
            for _, row in df.iterrows():
                row_str = " ".join(str(v) for v in row.values).lower()
                if any(word in row_str for word in query_words):
                    results.append(dict(row))
                    if len(results) >= 5:
                        break
            if results:
                return "\n".join(str(r) for r in results[:3])
            return "No matching records found in CSV."
        except Exception as exc:
            return f"CSV lookup error: {exc}"


@dataclass
class CalculatorTool(Tool):
    name: str = "calculator"
    description: str = (
        "Perform arithmetic calculations: addition, subtraction, "
        "multiplication, division, percentages, and totals."
    )
    trigger_keywords: list[str] = field(
        default_factory=lambda: [
            "calculate", "compute", "total", "sum", "percent",
            "how much", "how many", "cost of", "price of",
            "multiply", "divide", "add", "subtract",
        ]
    )

    def invoke(self, query: str) -> str:
        """Extract and evaluate simple arithmetic from the query."""
        import re

        # Look for patterns like "123 + 456" or "23% of 1000"
        # Percent pattern: X% of Y
        pct_match = re.search(r"(\d+(?:\.\d+)?)\s*%\s*of\s*(\d+(?:\.\d+)?)", query, re.I)
        if pct_match:
            pct, base = float(pct_match.group(1)), float(pct_match.group(2))
            result = (pct / 100) * base
            return f"{pct}% of {base} = {result:.2f}"

        # Simple expression pattern
        expr_match = re.search(
            r"(\d+(?:\.\d+)?)\s*([\+\-\*\/])\s*(\d+(?:\.\d+)?)", query
        )
        if expr_match:
            a, op, b = expr_match.groups()
            a, b = float(a), float(b)
            ops = {"+": a + b, "-": a - b, "*": a * b, "/": a / b if b != 0 else float("inf")}
            result = ops.get(op, "unknown")
            return f"{a} {op} {b} = {result}"

        return "Could not extract a calculable expression from the query."


@dataclass
class WeatherAPITool(Tool):
    name: str = "weather_api"
    description: str = (
        "Get current weather and forecast data for any location. "
        "Uses the keyless open-meteo.com public API."
    )
    trigger_keywords: list[str] = field(
        default_factory=lambda: [
            "weather", "forecast", "temperature", "rain", "storm",
            "wind", "humidity", "climate", "meteorolog",
        ]
    )

    def invoke(self, query: str) -> str:
        """Fetch weather from open-meteo (keyless, public API)."""
        import re
        import httpx

        # Try to extract location (default to London)
        location_match = re.search(
            r"(?:weather|forecast|temperature)\s+(?:in|at|for)?\s+([A-Za-z\s]+?)(?:\?|$|\.)",
            query,
            re.I,
        )
        location = location_match.group(1).strip() if location_match else "London"

        try:
            # Geocode
            geo_resp = httpx.get(
                "https://geocoding-api.open-meteo.com/v1/search",
                params={"name": location, "count": 1},
                timeout=10,
            )
            geo_data = geo_resp.json()
            if not geo_data.get("results"):
                return f"Could not find location: {location}"

            loc = geo_data["results"][0]
            lat, lon = loc["latitude"], loc["longitude"]
            city_name = loc.get("name", location)

            # Get weather
            weather_resp = httpx.get(
                "https://api.open-meteo.com/v1/forecast",
                params={
                    "latitude": lat,
                    "longitude": lon,
                    "current_weather": True,
                    "hourly": "temperature_2m,wind_speed_10m",
                },
                timeout=10,
            )
            weather = weather_resp.json().get("current_weather", {})
            temp = weather.get("temperature", "?")
            wind = weather.get("windspeed", "?")
            code = weather.get("weathercode", "?")

            return (
                f"Weather in {city_name}: {temp}°C, wind speed: {wind} km/h, "
                f"weather code: {code}"
            )
        except Exception as exc:
            return f"Weather API error: {exc}"


@dataclass
class CurrentDateTool(Tool):
    name: str = "current_date"
    description: str = (
        "Get the current date and time. Useful for time-sensitive "
        "questions about deadlines, schedules, or 'latest' information."
    )
    trigger_keywords: list[str] = field(
        default_factory=lambda: [
            "today", "current date", "now", "latest", "this year",
            "this month", "right now", "at present", "currently",
        ]
    )

    def invoke(self, query: str) -> str:
        from datetime import datetime, timezone
        now = datetime.now(timezone.utc)
        return f"Current date/time (UTC): {now.strftime('%Y-%m-%d %H:%M:%S')}"


# ── Registry ──────────────────────────────────────────────────────────────────

# Tool selection keywords in requirements that signal each tool
TOOL_SELECTION_SIGNALS = {
    "csv_lookup": [
        "catalogue", "catalog", "inventory", "price list", "data table",
        "csv", "spreadsheet", "stock", "parts", "sku", "procurement",
    ],
    "calculator": [
        "calculate", "compute", "arithmetic", "cost", "total",
        "pricing", "quantity", "budget", "financial",
    ],
    "weather_api": [
        "weather", "forecast", "climate", "temperature", "meteorolog",
        "outdoor", "shipping conditions",
    ],
    "current_date": [
        "current", "today", "latest", "real-time", "now", "this year",
        "schedule", "deadline", "date",
    ],
}


class ToolRegistry:
    """
    Manages all available tools.
    Key behaviour: select ONLY the tools the brief needs.
    An HR agent must NOT get a weather tool.
    """

    def __init__(self, csv_path: str = "") -> None:
        self._tools: dict[str, Tool] = {
            "csv_lookup": CSVLookupTool(csv_path=csv_path),
            "calculator": CalculatorTool(),
            "weather_api": WeatherAPITool(),
            "current_date": CurrentDateTool(),
        }

    def set_csv_path(self, csv_path: str) -> None:
        """Configure the CSV path for the csv_lookup tool."""
        self._tools["csv_lookup"].csv_path = csv_path  # type: ignore[attr-defined]

    def get_tool(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def select_tools(self, requirements: RequirementsDoc) -> list[str]:
        """
        Select only the tools relevant to the requirements.
        Uses keyword matching against requirements scope and topics.
        
        Returns: List of tool names (never more than the registry has).
        """
        req_text = " ".join([
            requirements.scope,
            requirements.document_summary,
            " ".join(requirements.must_answer_topics),
        ]).lower()

        selected: list[str] = []
        for tool_name, signals in TOOL_SELECTION_SIGNALS.items():
            if any(signal in req_text for signal in signals):
                selected.append(tool_name)
                logger.debug("Tool selected: %s", tool_name)

        # Always include current_date — minimal overhead, broad utility
        if "current_date" not in selected:
            selected.append("current_date")

        logger.info("Tools selected for this agent: %s", selected)
        return selected

    def describe_tools(self, tool_names: list[str]) -> str:
        """Return a formatted description of a list of tools."""
        if not tool_names:
            return "(no tools)"
        lines = []
        for name in tool_names:
            tool = self._tools.get(name)
            if tool:
                lines.append(f"- {name}: {tool.description}")
        return "\n".join(lines)

    def all_tool_names(self) -> list[str]:
        return list(self._tools.keys())
