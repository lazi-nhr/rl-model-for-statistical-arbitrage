import qrcode

def generate_colored_qr(link, filename="colored_qrcode.png"):
    qr = qrcode.QRCode(
        version=1,
        error_correction=qrcode.constants.ERROR_CORRECT_L,
        box_size=10,
        border=4,
    )
    qr.add_data(link)
    qr.make(fit=True)

    # Apply your specific hex colors here (include the '#' prefix)
    img = qr.make_image(
        fill_color="#FFFFFF",  # White QR code blocks
        back_color="#404040"   # Dark gray background
    )
    
    img.save(filename)
    print(f"Success! Colored QR code saved as '{filename}'")

if __name__ == "__main__":
    generate_colored_qr("https://www.google.com", "custom_color_qr.png")