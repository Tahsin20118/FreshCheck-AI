from django.contrib.auth import get_user_model
from django.test import TestCase
from django.urls import reverse

User = get_user_model()


class RegistrationTests(TestCase):
    def test_register_page_loads(self):
        self.assertEqual(self.client.get(reverse("accounts:register")).status_code, 200)

    def test_successful_registration_creates_user_hashes_password_and_logs_in(self):
        response = self.client.post(reverse("accounts:register"), {
            "username": "alice", "email": "alice@example.com",
            "password1": "Str0ng-pass-phrase!", "password2": "Str0ng-pass-phrase!",
        })
        self.assertRedirects(response, reverse("dashboard"))
        user = User.objects.get(username="alice")
        self.assertNotEqual(user.password, "Str0ng-pass-phrase!")  # hashed
        self.assertTrue(user.check_password("Str0ng-pass-phrase!"))
        self.assertEqual(int(self.client.session["_auth_user_id"]), user.pk)

    def test_mismatched_passwords_rejected(self):
        response = self.client.post(reverse("accounts:register"), {
            "username": "bob", "password1": "Str0ng-pass-phrase!", "password2": "different",
        })
        self.assertEqual(response.status_code, 200)
        self.assertFalse(User.objects.filter(username="bob").exists())

    def test_weak_password_rejected(self):
        response = self.client.post(reverse("accounts:register"), {
            "username": "bob", "password1": "12345678", "password2": "12345678",
        })
        self.assertEqual(response.status_code, 200)
        self.assertFalse(User.objects.filter(username="bob").exists())

    def test_duplicate_username_rejected(self):
        User.objects.create_user("alice", password="x")
        response = self.client.post(reverse("accounts:register"), {
            "username": "alice", "password1": "Str0ng-pass-phrase!", "password2": "Str0ng-pass-phrase!",
        })
        self.assertEqual(response.status_code, 200)
        self.assertEqual(User.objects.filter(username="alice").count(), 1)


class LoginLogoutTests(TestCase):
    def setUp(self):
        self.user = User.objects.create_user("carol", password="Str0ng-pass-phrase!")

    def test_login_with_valid_credentials(self):
        response = self.client.post(reverse("accounts:login"),
                                    {"username": "carol", "password": "Str0ng-pass-phrase!"})
        self.assertRedirects(response, reverse("dashboard"))
        self.assertIn("_auth_user_id", self.client.session)

    def test_login_with_wrong_password_fails(self):
        response = self.client.post(reverse("accounts:login"),
                                    {"username": "carol", "password": "wrong"})
        self.assertEqual(response.status_code, 200)
        self.assertNotIn("_auth_user_id", self.client.session)

    def test_logout(self):
        self.client.force_login(self.user)
        response = self.client.post(reverse("accounts:logout"))
        self.assertRedirects(response, reverse("home"))
        self.assertNotIn("_auth_user_id", self.client.session)


class ProtectedPageTests(TestCase):
    def test_anonymous_users_are_redirected_to_login(self):
        for name in ("dashboard", "predictions:upload", "predictions:history"):
            url = reverse(name)
            response = self.client.get(url)
            self.assertRedirects(response, f"{reverse('accounts:login')}?next={url}", msg_prefix=name)

    def test_home_is_public(self):
        self.assertEqual(self.client.get(reverse("home")).status_code, 200)
