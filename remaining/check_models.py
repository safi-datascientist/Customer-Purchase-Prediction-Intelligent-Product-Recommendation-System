import pickle
import __main__


class CustomerSystem:
    pass


__main__.CustomerSystem = CustomerSystem


files = [
    "customer_purchase_recommendation.pkl",
    "model/customer_purchase_recommendation.pkl"
]


for file in files:

    print("\n==============================")
    print("FILE:", file)
    print("==============================")

    try:

        with open(file, "rb") as f:
            obj = pickle.load(f)

        print("TYPE:", type(obj))

        if hasattr(obj, "shape"):
            print("SHAPE:", obj.shape)

        if hasattr(obj, "__dict__"):
            print(
                "ATTRIBUTES:",
                obj.__dict__.keys()
            )

    except Exception as e:

        print("ERROR:", e)