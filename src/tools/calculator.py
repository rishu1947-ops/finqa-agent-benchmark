import numexpr as ne
def calculator(expression: str) -> str:
    """Evaluates a mathematical expression and returns the result as a string.
    Use this for all arithmetic operations on financial numbers."""
    
    try:
        result = round(float(ne.evaluate(expression)), 4)
        return str(result)
    
    except (SyntaxError, TypeError, KeyError, ZeroDivisionError) as e:
        return f"Invalid expression {expression}. Error details: {e} "

# Case 1: Normal calculation
