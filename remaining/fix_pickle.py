
import pickle

from model.customer_syestem import CustomerSystem


OLD_MODEL = "customer_purchase_recommendation.pkl"


class CustomUnpickler(pickle.Unpickler):

    def find_class(self, module, name):

        if module == "__main__" and name == "CustomerSystem":

            return CustomerSystem

        return super().find_class(module, name)


print("Loading old pickle...")

with open(OLD_MODEL, "rb") as f:

    system = CustomUnpickler(f).load()


print("Old pickle loaded successfully.")

print("Loaded type:")
print(type(system))


print("\nSaving corrected pickle...")

with open(OLD_MODEL, "wb") as f:

    pickle.dump(
        system,
        f
    )


print("\n===================================")
print("PICKLE FIXED")
print("===================================")

print("Best Model:", system.best_model)
print("Type:", type(system))

