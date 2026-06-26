def calculate_speed_fine(posted_limit: float,actual_speed: float) -> float:
    """
    Calculate the fime amount for over speeding violations.
    Takes the actual posted sign limit and the actual speed of vehicle.
    """
    if actual_speed <= posted_limit:
        return 0.0

    excess_speed = actual_speed - posted_limit
    # Law states 100 penalty for every 1km/h over the limit
    fine = excess_speed * 100.0
    return float(fine)

def mock_total_wallet_deduction(vehicle_id: str, total_fine_amount: float) -> str:
    """
    Simulate a digital wallet of FASTag transaction deduction at the toll booth scanner.
    Takes the vehicle identification number string and the total fine amount float
    """
    if total_fine_amount <= 0:
        return f"Vehicle {vehicle_id} cleared. No outstanding fine deduction needed."

    # Simulation a transaction confirmation event
    return f"SUCCESS: Deducted {total_fine_amount: .2f}Rs from FASTag wallet linked to vehicle {vehicle_id}."