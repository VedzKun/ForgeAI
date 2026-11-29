"""
tests/unit/test_tool_registry.py
----------------------------------
Tests for the tool registry and tool selection logic.
"""
import pytest

from forge.tools.registry import (
    CalculatorTool,
    CSVLookupTool,
    CurrentDateTool,
    ToolRegistry,
    WeatherAPITool,
)


class TestCalculatorTool:
    def setup_method(self):
        self.tool = CalculatorTool()

    def test_addition(self):
        result = self.tool.invoke("What is 123 + 456?")
        assert "579" in result

    def test_multiplication(self):
        result = self.tool.invoke("Calculate 12 * 8")
        assert "96" in result

    def test_percentage(self):
        result = self.tool.invoke("What is 20% of 500?")
        assert "100" in result

    def test_no_match(self):
        result = self.tool.invoke("What is the weather like?")
        assert "Could not extract" in result

    def test_should_invoke_on_calculation_query(self):
        assert self.tool.should_invoke("calculate the total cost")
        assert self.tool.should_invoke("what is the sum of")
        assert not self.tool.should_invoke("what is the HR policy on leave?")


class TestCurrentDateTool:
    def setup_method(self):
        self.tool = CurrentDateTool()

    def test_returns_date_string(self):
        result = self.tool.invoke("What is today's date?")
        assert "Current date/time" in result
        assert "UTC" in result

    def test_should_invoke_on_date_query(self):
        assert self.tool.should_invoke("what is today's date?")
        assert self.tool.should_invoke("what is the latest update?")
        # "current" alone is not a trigger (tool uses "current date" as 2-word phrase)
        assert not self.tool.should_invoke("tell me about the leave policy")


class TestToolRegistry:
    def setup_method(self):
        self.registry = ToolRegistry()

    def test_all_tools_available(self):
        names = self.registry.all_tool_names()
        assert "csv_lookup" in names
        assert "calculator" in names
        assert "weather_api" in names
        assert "current_date" in names

    def test_hr_agent_does_not_get_weather_tool(self, sample_requirements):
        """An HR policy agent must NOT receive the weather tool — factory defect test."""
        selected = self.registry.select_tools(sample_requirements)
        assert "weather_api" not in selected, (
            "HR agent incorrectly received weather_api tool — factory defect!"
        )

    def test_hr_agent_gets_current_date(self, sample_requirements):
        """Current date is always included."""
        selected = self.registry.select_tools(sample_requirements)
        assert "current_date" in selected

    def test_procurement_agent_gets_csv_and_calculator(self):
        """A procurement agent should get csv_lookup and calculator."""
        from forge.models import RequirementsDoc

        procurement_req = RequirementsDoc(
            brief="Ship spares procurement assistant",
            scope="Help engineers find spare parts, check prices, and calculate order costs",
            audience="Ship engineers",
            tone="Technical and precise",
            must_answer_topics=["spare parts catalogue", "pricing", "inventory", "lead times"],
            must_refuse_topics=["direct purchases"],
            document_summary="Parts catalogue CSV and supplier PDFs",
        )
        selected = self.registry.select_tools(procurement_req)
        assert "csv_lookup" in selected
        assert "calculator" in selected

    def test_get_tool_returns_none_for_unknown(self):
        assert self.registry.get_tool("nonexistent_tool") is None

    def test_describe_tools_formats_correctly(self, sample_requirements):
        selected = self.registry.select_tools(sample_requirements)
        description = self.registry.describe_tools(selected)
        assert description != "(no tools)"
        for tool_name in selected:
            assert tool_name in description

    def test_csv_path_configured(self, tmp_path):
        csv_file = tmp_path / "data.csv"
        csv_file.write_text("name,price\nitem_a,10\nitem_b,20\n")
        registry = ToolRegistry(csv_path=str(csv_file))
        tool = registry.get_tool("csv_lookup")
        assert tool is not None
        result = tool.invoke("find item_a")
        assert "item_a" in result or "10" in result
