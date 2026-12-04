# Makes olfbench.tests a package so pytest puts the REPO ROOT on sys.path
# (not olfbench/tests), which is what lets `import olfbench` work in the tests.
