import numexpr as ne
def calculator(expression: str) -> str:
    try:
        result = round(float(ne.evaluate(expression)), 4)
        return str(result)
    
    except (SyntaxError, TypeError, KeyError, ZeroDivisionError) as e:
        return f"Invalid expression {expression}. Error details: {e} "

# Case 1: Normal calculation
print(calculator("8.1 / 56.0 * 100"))   

# Case 2: Invalid expression
print(calculator("divide(8.1, 56.0)"))     
 
# Case 3: Division by zero
print(calculator("100 / 0")) 